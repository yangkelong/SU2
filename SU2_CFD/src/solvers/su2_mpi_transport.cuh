/*!
 * \file su2_mpi_transport.cuh
 * \brief One GPU per MPI process. Local stream dependencies, no cross-process pointers.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

class MpiTransport {
  MPI_Comm comm;
  int rank, size;
  struct Slice {
    unsigned* ids = nullptr;
    std::vector<unsigned> end;
    double* device = nullptr;
    double* host = nullptr;
    unsigned offset(int pair) const { return pair < 0 ? 0 : end[pair+1]; }
    unsigned count(int kind, int pair) const {
      return end[pair >= 0 ? pair+2 : (kind > 0 || kind == -6) ? 0 : 1] - offset(pair);
    }
  };
  struct Peer { Slice send, recv; };
  std::vector<Peer> peers;
  cudaStream_t transfer{};
  cudaEvent_t ready{}, arrived{};
  std::vector<MPI_Request> requests;
  std::vector<double> staging;
  std::vector<char> collect;
  bool direct = false;
  void fail(const char* message) {
    std::cerr << "CUDA MPI rank " << rank << ": " << message << std::endl;
    MPI_Abort(comm, 1);
  }
#ifdef SU2_CUDA_NCCL
  ncclComm_t nccl{};
  void check(ncclResult_t code) {
    if (code != ncclSuccess) fail(ncclGetErrorString(code));
  }
#endif
 public:
  unsigned *rows = nullptr, *offsets = nullptr, inner = 0;
  double* ranges = nullptr;

  template <class Solver>
  MpiTransport(const Options& o, const Mesh& mesh, Solver& solver, unsigned width)
      : comm(MPI_Comm_f2c(o.mpiComm)), rank(o.mpiRank), size(o.devices), peers(size), requests(2 * size) {
    const char* env = std::getenv("SU2_CUDA_COMM");
#ifdef SU2_CUDA_NCCL
    direct = !env || std::string(env) == "NCCL";
#endif
    if (env && !direct && std::string(env) != "HOST") fail("Requested SU2_CUDA_COMM unavailable (HOST or NCCL).");
    int modes = direct;
    MPI_Allreduce(MPI_IN_PLACE, &modes, 1, MPI_INT, MPI_SUM, comm);
    if (modes && modes != size) fail("Ranks selected different communication backends.");
#ifdef SU2_CUDA_NCCL
    if (direct) {
      ncclUniqueId id;
      if (!rank) check(ncclGetUniqueId(&id));
      MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, comm);
      check(ncclCommInitRank(&nccl, size, id, rank));
    }
#endif
    int device;
    char pci[32]{};
    gpuErrChk(cudaGetDevice(&device));
    gpuErrChk(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
    std::cout << "CUDA MPI rank " << rank << " GPU " << pci << " owned " << o.points << " ghosts "
              << o.nodes-o.points << " transport " << (direct ? "NCCL" : "HOST") << std::endl;
    gpuErrChk(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    gpuErrChk(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    gpuErrChk(cudaEventCreateWithFlags(&arrived,cudaEventDisableTiming));
    offsets = solver.upload(mesh.offsets);
    if (o.wang()) ranges = solver.template allocate<double>(size_t(size) * 2 * solver.fieldCount());
    if (o.steps) {
      std::vector<unsigned> interior, exterior;
      for (unsigned i = 0; i < o.points; ++i) {
        bool boundary = false;
        for (unsigned a = mesh.row[i]; a < mesh.row[i+1]; ++a) {
          auto& e = mesh.edges[abs(mesh.incident[a])-1];
          boundary |= e.left >= o.points || e.right >= o.points;
        }
        (boundary ? exterior : interior).push_back(i);
      }
      inner = interior.size();
      interior.insert(interior.end(),exterior.begin(),exterior.end());
      rows = solver.upload(interior);
    }
    auto setup = [&](Slice& s, const auto& ids, const auto& ends) {
      s.ids = solver.upload(ids);
      s.end = ends;
      size_t capacity = size_t(width) * ends[1];
      for (size_t j = 2; j < ends.size(); ++j)
        capacity = std::max(capacity, size_t(ends[j]-ends[j-1]) * (width+1+(o.steps ? width*width : 0)));
      if (!capacity) return;
      if (capacity > INT_MAX) fail("MPI halo exceeds the count limit.");
      s.device = solver.template allocate<double>(capacity);
      if (!direct) gpuErrChk(cudaMallocHost(&s.host, capacity * sizeof(double)));
    };
    for (int p = 0; p < size; ++p) {
      const auto& e = mesh.peers[p];
      setup(peers[p].send,e.send,e.sendEnd);
      setup(peers[p].recv,e.recv,e.recvEnd);
    }
  }
  ~MpiTransport() {
    gpuErrChk(cudaStreamSynchronize(transfer));
#ifdef SU2_CUDA_NCCL
    if (direct) check(ncclCommDestroy(nccl));
#endif
    for (auto& p : peers) for (auto* s : {&p.send,&p.recv})
      if (s->host) gpuErrChk(cudaFreeHost(s->host));
    gpuErrChk(cudaEventDestroy(ready));
    gpuErrChk(cudaEventDestroy(arrived));
    gpuErrChk(cudaStreamDestroy(transfer));
  }

  template <class T>
  void gather(const T* in, T* out, unsigned count, cudaStream_t stream) {
    const size_t bytes = count * sizeof(T);
#ifdef SU2_CUDA_NCCL
    if (direct) {
      check(ncclAllGather(in,out,bytes,ncclChar,nccl,stream));
      return;
    }
#endif
    collect.resize(bytes*(size+1));
    gpuErrChk(cudaMemcpyAsync(collect.data(),in,bytes,cudaMemcpyDeviceToHost,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    MPI_Allgather(collect.data(),bytes,MPI_BYTE,collect.data()+bytes,bytes,MPI_BYTE,comm);
    gpuErrChk(cudaMemcpyAsync(out,collect.data()+bytes,bytes*size,cudaMemcpyHostToDevice,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
  }
  void sum(double* field, unsigned count, cudaStream_t stream) {
#ifdef SU2_CUDA_NCCL
    if (direct) {
      check(ncclAllReduce(field,field,count,ncclDouble,ncclSum,nccl,stream));
      return;
    }
#endif
    staging.resize(count);
    gpuErrChk(cudaMemcpyAsync(staging.data(),field,count*sizeof(double),cudaMemcpyDeviceToHost,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    MPI_Allreduce(MPI_IN_PLACE,staging.data(),count,MPI_DOUBLE,MPI_SUM,comm);
    gpuErrChk(cudaMemcpyAsync(field,staging.data(),count*sizeof(double),cudaMemcpyHostToDevice,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
  }

  template <int K, int D, class Work>
  void exchange(View<D> v, Options o, cudaStream_t compute, int pair, size_t width, Work internalRows) {
    gpuErrChk(cudaEventRecord(ready,compute));
    gpuErrChk(cudaStreamWaitEvent(transfer,ready,0));
    for (auto& peer : peers) {
      auto& s = peer.send;
      unsigned n = s.count(K,pair);
      if (!n) continue;
      exchangeFields<K,true><<<blocks(n),threads,0,transfer>>>(n,s.ids+s.offset(pair),v,s.device,o);
      if (!direct) gpuErrChk(cudaMemcpyAsync(s.host,s.device,n*width*sizeof(double),cudaMemcpyDeviceToHost,transfer));
    }
    internalRows();
#ifdef SU2_CUDA_NCCL
    if (direct) {
      check(ncclGroupStart());
      for (int p = 0; p < size; ++p) {
        auto& s = peers[p].send;
        auto& r = peers[p].recv;
        if (s.count(K,pair)) check(ncclSend(s.device,s.count(K,pair)*width,ncclDouble,p,nccl,transfer));
        if (r.count(K,pair)) check(ncclRecv(r.device,r.count(K,pair)*width,ncclDouble,p,nccl,transfer));
      }
      check(ncclGroupEnd());
    } else
#endif
    {
      int n = 0;
      for (int p = 0; p < size; ++p) {
        auto& r = peers[p].recv;
        if (r.count(K,pair))
          MPI_Irecv(r.host,r.count(K,pair)*width,MPI_DOUBLE,p,42,comm,&requests[n++]);
      }
      gpuErrChk(cudaStreamSynchronize(transfer));
      for (int p = 0; p < size; ++p) {
        auto& s = peers[p].send;
        if (s.count(K,pair))
          MPI_Isend(s.host,s.count(K,pair)*width,MPI_DOUBLE,p,42,comm,&requests[n++]);
      }
      MPI_Waitall(n,requests.data(),MPI_STATUSES_IGNORE);
    }
    for (auto& peer : peers) {
      auto& r = peer.recv;
      unsigned n = r.count(K,pair);
      if (!n) continue;
      if (!direct) gpuErrChk(cudaMemcpyAsync(r.device,r.host,n*width*sizeof(double),cudaMemcpyHostToDevice,transfer));
      exchangeFields<K,false><<<blocks(n),threads,0,transfer>>>(n,r.ids+r.offset(pair),v,r.device,o);
    }
    gpuErrChk(cudaEventRecord(arrived,transfer));
    gpuErrChk(cudaStreamWaitEvent(compute,arrived,0));
  }
};
