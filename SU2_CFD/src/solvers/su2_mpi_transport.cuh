/*!
 * \file su2_mpi_transport.cuh
 * \brief One GPU per MPI process. Local stream dependencies, no cross-process pointers.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

// CUDA-aware MPI is opt-in. A CUDA build alone does not guarantee that the
// loaded MPI library accepts device pointers (e.g. MPIR_CVAR_ENABLE_GPU=0).
inline bool cudaAwareMpiAvailable() {
#if defined(MPICH_NUMVERSION) && defined(MPIX_GPU_SUPPORT_CUDA)
  return MPIX_Query_cuda_support() != 0;
#elif defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
  return MPIX_Query_cuda_support() != 0;
#else
  return false;
#endif
}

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
  std::vector<Peer> peers, oversetPeers;
  cudaStream_t transfer{};
  cudaEvent_t ready{}, arrived{};
  std::vector<MPI_Request> requests;
  std::vector<double> staging;
  std::vector<char> collect;
  bool useNccl = false, cudaAware = false;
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
  template <class Length>
  void transferBuffers(Length length, std::vector<Peer>& links) {
#ifdef SU2_CUDA_NCCL
    if (useNccl) {
      check(ncclGroupStart());
      for (int p = 0; p < size; ++p) {
        auto& s = links[p].send;
        auto& r = links[p].recv;
        if (length(s)) check(ncclSend(s.device,length(s),ncclDouble,p,nccl,transfer));
        if (length(r)) check(ncclRecv(r.device,length(r),ncclDouble,p,nccl,transfer));
      }
      check(ncclGroupEnd());
    } else
#endif
    {
      // The last unpack may still read the receive buffers. Complete it
      // and this iteration's pack before MPI touches either device pointer.
      gpuErrChk(cudaStreamSynchronize(transfer));
      int n = 0;
      for (int p = 0; p < size; ++p) {
        auto& r = links[p].recv;
        if (length(r))
          MPI_Irecv(cudaAware ? r.device : r.host,length(r),MPI_DOUBLE,p,42,comm,&requests[n++]);
      }
      for (int p = 0; p < size; ++p) {
        auto& s = links[p].send;
        if (length(s))
          MPI_Isend(cudaAware ? s.device : s.host,length(s),MPI_DOUBLE,p,42,comm,&requests[n++]);
      }
      MPI_Waitall(n,requests.data(),MPI_STATUSES_IGNORE);
    }
  }

 public:
  unsigned *rows = nullptr, *offsets = nullptr, inner = 0;
  double* ranges = nullptr;

  template <class Solver>
  MpiTransport(const Options& o, const Mesh& mesh, Solver& solver, unsigned width)
      : comm(MPI_Comm_f2c(o.mpiComm)), rank(o.mpiRank), size(o.devices), peers(size), requests(2 * size) {
    const char* env = std::getenv("SU2_CUDA_COMM");
#ifdef SU2_CUDA_NCCL
    useNccl = !env || std::string(env) == "NCCL";
#endif
    cudaAware = env && std::string(env) == "MPI_DIRECT";
    if (env && !useNccl && !cudaAware && std::string(env) != "HOST")
      fail("Requested SU2_CUDA_COMM unavailable (HOST, MPI_DIRECT or NCCL).");
    const int mode = useNccl ? 1 : cudaAware ? 2 : 0;
    int rootMode = mode;
    MPI_Bcast(&rootMode, 1, MPI_INT, 0, comm);
    if (mode != rootMode) fail("Ranks selected different communication backends.");
    if (cudaAware && !cudaAwareMpiAvailable())
      fail("MPI_DIRECT requires CUDA-aware MPI. Check MPIX_Query_cuda_support or use HOST.");
#ifdef SU2_CUDA_NCCL
    if (useNccl) {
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
              << o.nodes-o.points << " transport " << (useNccl ? "NCCL" : cudaAware ? "MPI_DIRECT" : "HOST") << std::endl;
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
      if (!useNccl && !cudaAware) gpuErrChk(cudaMallocHost(&s.host, capacity * sizeof(double)));
    };
    for (int p = 0; p < size; ++p) {
      const auto& e = mesh.peers[p];
      setup(peers[p].send,e.send,e.sendEnd);
      setup(peers[p].recv,e.recv,e.recvEnd);
    }
    if (o.overset) {
      oversetPeers.resize(size);
      for (int p = 0; p < size; ++p) {
        const auto& e = mesh.overset.peers[p];
        const unsigned ns = e.send.size(), nr = e.recv.size();
        setup(oversetPeers[p].send, e.send, std::vector<unsigned>{ns, ns});
        setup(oversetPeers[p].recv, e.recv, std::vector<unsigned>{nr, nr});
      }
    }
    if ((useNccl || cudaAware) && size > 1) {
      // Establish lazy device connections before the first timed solve.
      // Only touch transport scratch, never the solution or Krylov state.
      auto length = [width](const Slice& s) {
        return s.device ? std::max<size_t>(1, size_t(width) * s.end[1]) : 0;
      };
      for (auto& peer : peers) {
        auto& s = peer.send;
        if (s.device) gpuErrChk(cudaMemsetAsync(s.device, 0, sizeof(double) * length(s), transfer));
      }
      transferBuffers(length, peers);
      auto* scratch = solver.template allocate<double>(size + 1);
      gpuErrChk(cudaMemsetAsync(scratch, 0, sizeof(double), transfer));
      if (o.steps) sum(scratch, 1, transfer);
      gather(scratch, scratch + 1, 1, transfer);
      gpuErrChk(cudaStreamSynchronize(transfer));
    }
  }
  ~MpiTransport() {
    gpuErrChk(cudaStreamSynchronize(transfer));
#ifdef SU2_CUDA_NCCL
    if (useNccl) check(ncclCommDestroy(nccl));
#endif
    for (auto* group : {&peers, &oversetPeers})
      for (auto& p : *group)
        for (auto* s : {&p.send,&p.recv})
          if (s->host) gpuErrChk(cudaFreeHost(s->host));
    gpuErrChk(cudaEventDestroy(ready));
    gpuErrChk(cudaEventDestroy(arrived));
    gpuErrChk(cudaStreamDestroy(transfer));
  }

  template <class T>
  void gather(const T* in, T* out, unsigned count, cudaStream_t stream) {
    const size_t bytes = count * sizeof(T);
#ifdef SU2_CUDA_NCCL
    if (useNccl) {
      check(ncclAllGather(in,out,bytes,ncclChar,nccl,stream));
      return;
    }
#endif
    if (cudaAware) {
      gpuErrChk(cudaStreamSynchronize(stream));
      MPI_Allgather(in, bytes, MPI_BYTE, out, bytes, MPI_BYTE, comm);
      return;
    }
    collect.resize(bytes*(size+1));
    gpuErrChk(cudaMemcpyAsync(collect.data(),in,bytes,cudaMemcpyDeviceToHost,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    MPI_Allgather(collect.data(),bytes,MPI_BYTE,collect.data()+bytes,bytes,MPI_BYTE,comm);
    gpuErrChk(cudaMemcpyAsync(out,collect.data()+bytes,bytes*size,cudaMemcpyHostToDevice,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
  }
  void sum(double* field, unsigned count, cudaStream_t stream) {
#ifdef SU2_CUDA_NCCL
    if (useNccl) {
      check(ncclAllReduce(field,field,count,ncclDouble,ncclSum,nccl,stream));
      return;
    }
#endif
    if (cudaAware) {
      gpuErrChk(cudaStreamSynchronize(stream));
      MPI_Allreduce(MPI_IN_PLACE, field, count, MPI_DOUBLE, MPI_SUM, comm);
      return;
    }
    staging.resize(count);
    gpuErrChk(cudaMemcpyAsync(staging.data(),field,count*sizeof(double),cudaMemcpyDeviceToHost,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    MPI_Allreduce(MPI_IN_PLACE,staging.data(),count,MPI_DOUBLE,MPI_SUM,comm);
    gpuErrChk(cudaMemcpyAsync(field,staging.data(),count*sizeof(double),cudaMemcpyHostToDevice,stream));
    gpuErrChk(cudaStreamSynchronize(stream));
  }

  template <int K, int D, class Work>
  void exchange(View<D> v, Options o, cudaStream_t compute, int pair, size_t width, Work internalRows) {
    auto& links = K == -7 || K == -8 ? oversetPeers : peers;
    gpuErrChk(cudaEventRecord(ready,compute));
    gpuErrChk(cudaStreamWaitEvent(transfer,ready,0));
    for (auto& peer : links) {
      auto& s = peer.send;
      unsigned n = s.count(K,pair);
      if (!n) continue;
      exchangeFields<K,true><<<blocks(n),threads,0,transfer>>>(n,s.ids+s.offset(pair),v,s.device,o);
      if (!useNccl && !cudaAware) gpuErrChk(cudaMemcpyAsync(s.host,s.device,n*width*sizeof(double),cudaMemcpyDeviceToHost,transfer));
    }
    internalRows();
    transferBuffers([&](const Slice& s) { return size_t(s.count(K, pair)) * width; }, links);
    for (auto& peer : links) {
      auto& r = peer.recv;
      unsigned n = r.count(K,pair);
      if (!n) continue;
      if (!useNccl && !cudaAware) gpuErrChk(cudaMemcpyAsync(r.device,r.host,n*width*sizeof(double),cudaMemcpyHostToDevice,transfer));
      exchangeFields<K,false><<<blocks(n),threads,0,transfer>>>(n,r.ids+r.offset(pair),v,r.device,o);
    }
    gpuErrChk(cudaEventRecord(arrived,transfer));
    gpuErrChk(cudaStreamWaitEvent(compute,arrived,0));
  }
};
