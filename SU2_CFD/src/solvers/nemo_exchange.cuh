/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#ifdef SU2_CUDA_MPI
template <class T, bool scatter>
__global__ void TransferPoints(size_t count, unsigned width, const unsigned* points, const T* source,
                               T* dest, size_t origin) {
  for (size_t q = blockIdx.x * size_t(blockDim.x) + threadIdx.x; q < count;
       q += size_t(gridDim.x) * blockDim.x) {
    const size_t addr = (points[q / width] - origin) * width + q % width;
    if constexpr (scatter) dest[addr] = source[q];
    else dest[q] = source[addr];
  }
}

class Halo {
  struct Plan {
    Buffer<unsigned> send, recv;
    const std::vector<Transfer> sends, receives;
    explicit Plan(const HaloPlan& p) : send(p.send), recv(p.recv), sends(p.sends), receives(p.receives) {}
  };
  struct Staging {
    double* data = nullptr;
    explicit Staging(size_t n) {
      if (n) Check(cudaMallocHost(&data, n * sizeof(double)), "MPI staging allocation");
    }
    ~Staging() { if (data) cudaFreeHost(data); }
    Staging(const Staging&) = delete;
    Staging& operator=(const Staging&) = delete;
  };
  MPI_Comm comm = MPI_COMM_NULL;
  enum class Transport : int { Host = 1, Direct = 2, Nccl = 4, NoCudaMpi = 8, NoNccl = 16, Invalid = 32 };
  const Transport transport;
#ifdef SU2_CUDA_NCCL
  ncclComm_t nccl = nullptr;
#endif
  Plan nodes, sides;
  Buffer<double> send, recv;
  Staging outgoing, incoming;
  std::vector<MPI_Request> requests;
  std::vector<double> scalar;

  static Transport Select(const Distributed& part) {
    if (!part.active) return Transport::Host;
    const auto* env = std::getenv("SU2_CUDA_COMM");
    const std::string name = env ? env : "HOST";
    auto mode = Transport::Invalid;
    if (name == "HOST") mode = Transport::Host;
    if (name == "MPI_DIRECT") {
      mode = Transport::NoCudaMpi;
#if (defined(MPICH_NUMVERSION) && defined(MPIX_GPU_SUPPORT_CUDA)) || (defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA)
      if (MPIX_Query_cuda_support()) mode = Transport::Direct;
#endif
    }
    if (name == "NCCL") {
#ifdef SU2_CUDA_NCCL
      mode = Transport::Nccl;
#else
      mode = Transport::NoNccl;
#endif
    }
    // All ranks must agree before any of them enters a NCCL collective.
    int modes = static_cast<int>(mode);
    if (MPI_Allreduce(MPI_IN_PLACE, &modes, 1, MPI_INT, MPI_BOR, MPI_Comm_f2c(part.communicator)) != MPI_SUCCESS)
      throw std::runtime_error("NEMO transport selection failed.");
    if (modes & static_cast<int>(Transport::NoCudaMpi))
      throw std::runtime_error("MPI_DIRECT requires a CUDA-aware MPI runtime on every rank.");
    if (modes & static_cast<int>(Transport::NoNccl))
      throw std::runtime_error("NEMO NCCL transport requires -Dcuda-nccl-root on every rank.");
    if (mode == Transport::Invalid || modes != static_cast<int>(mode))
      throw std::runtime_error("Set SU2_CUDA_COMM consistently on every rank to HOST, MPI_DIRECT or NCCL.");
    return mode;
  }

#ifdef SU2_CUDA_NCCL
  static void CheckNccl(ncclResult_t status) {
    if (status != ncclSuccess)
      throw std::runtime_error(std::string("NEMO NCCL transport: ") + ncclGetErrorString(status));
  }

  void InitNccl() {
    int size = 0, rank = 0;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    ncclUniqueId id{};
    int status = rank == 0 ? ncclGetUniqueId(&id) : ncclSuccess;
    if (MPI_Bcast(&status, 1, MPI_INT, 0, comm) != MPI_SUCCESS)
      throw std::runtime_error("NEMO NCCL setup failed.");
    CheckNccl(static_cast<ncclResult_t>(status));
    if (MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, comm) != MPI_SUCCESS)
      throw std::runtime_error("NEMO NCCL ID broadcast failed.");
    CheckNccl(ncclCommInitRank(&nccl, size, id, rank));
  }

  template <class Route>
  void NcclExchange(const Route& plan, const void* sendData, void* recvData, size_t stride) {
    // Pack, NCCL and unpack use the same stream. No host staging or
    // readiness synchronization is needed, including the periodic path.
    CheckNccl(ncclGroupStart());
    ncclResult_t status = ncclSuccess;
    for (const auto& m : plan.receives)
      if (m.count && status == ncclSuccess)
        status = ncclRecv(static_cast<unsigned char*>(recvData) + m.offset * stride,
                          m.count * stride, ncclUint8, m.peer, nccl, nullptr);
    for (const auto& m : plan.sends)
      if (m.count && status == ncclSuccess)
        status = ncclSend(static_cast<const unsigned char*>(sendData) + m.offset * stride,
                          m.count * stride, ncclUint8, m.peer, nccl, nullptr);
    const auto end = ncclGroupEnd();
    CheckNccl(status);
    CheckNccl(end);
  }
#endif

  static void Post(bool receiving, const Transfer& m, size_t stride, void* data, MPI_Comm comm, MPI_Request* req) {
    if (m.count > INT_MAX / stride) throw std::runtime_error("NEMO halo message exceeds the MPI count limit.");
    auto* address = static_cast<unsigned char*>(data) + stride * m.offset;
    const int count = static_cast<int>(m.count * stride);
    const int rc = receiving ? MPI_Irecv(address, count, MPI_BYTE, m.peer, 0, comm, req)
                             : MPI_Isend(address, count, MPI_BYTE, m.peer, 0, comm, req);
    if (rc != MPI_SUCCESS) throw std::runtime_error("NEMO MPI point-to-point exchange failed.");
  }

  template <class T>
  void Exchange(const Plan& plan, const T* src, T* dest, unsigned width, size_t offset) {
    if (comm == MPI_COMM_NULL) return;
    const size_t ns = plan.send.bytes / sizeof(unsigned) * width, nr = plan.recv.bytes / sizeof(unsigned) * width;
    if (!ns && !nr) return;
    auto* out = reinterpret_cast<T*>(send.data);
    auto* in = reinterpret_cast<T*>(recv.data);
    // All kernels use the same stream. Finish the previous unpack before
    // admitting an incoming device write to that buffer.
    if (ns)
      TransferPoints<T, false><<<std::min<size_t>((ns + 255) / 256, 65535), 256>>>(ns, width, plan.send.data, src, out, 0);
    Communicate(plan, out, in, ns, nr, width);
    if (nr)
      TransferPoints<T, true><<<std::min<size_t>((nr + 255) / 256, 65535), 256>>>(nr, width, plan.recv.data, in, dest, offset);
    Check(cudaGetLastError(), "MPI halo exchange");
  }

  template <class Route, class T>
  void Communicate(const Route& plan, T* out, T* in, size_t ns, size_t nr, unsigned width) {
    if (!ns && !nr) return;
#ifdef SU2_CUDA_NCCL
    if (nccl) return NcclExchange(plan, out, in, width * sizeof(T));
#endif
    const bool direct = transport == Transport::Direct;
    if (!direct && ns)
      Check(cudaMemcpyAsync(outgoing.data, out, ns * sizeof(T), cudaMemcpyDeviceToHost), "pack MPI halo");
    Check(cudaStreamSynchronize(nullptr), "MPI send readiness");
    unsigned pending = 0;
    for (const auto& m : plan.receives)
      Post(true, m, width * sizeof(T), direct ? static_cast<void*>(in) : incoming.data, comm, &requests[pending++]);
    for (const auto& m : plan.sends)
      Post(false, m, width * sizeof(T), direct ? static_cast<void*>(out) : outgoing.data, comm, &requests[pending++]);
    if (MPI_Waitall(static_cast<int>(pending), requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
      throw std::runtime_error("NEMO MPI halo wait failed.");
    if (!direct && nr)
      Check(cudaMemcpyAsync(in, incoming.data, nr * sizeof(T), cudaMemcpyHostToDevice), "unpack MPI halo");
  }

  static size_t Capacity(size_t nPoints, size_t nSides) {
    return std::max(nPoints * maxPrim * 3, (nSides + sizeof(double) - 1) / sizeof(double));
  }

 public:
  // Periodic and ordinary halo operations are serialized in the same
  // stream, so they share pinned staging and request storage.
  double* PeriodicExchange(const HaloPlan& plan, double* out, double* in, unsigned width) {
    if (comm == MPI_COMM_NULL) return out;
    const auto count = plan.sends.size() + plan.receives.size();
    if (count > requests.size()) requests.resize(count);
    Communicate(plan, out, in, plan.send.size()*width, plan.recv.size()*width, width);
    return in;
  }
  explicit Halo(const Distributed& p)
      : transport(Select(p)), nodes(p.nodes), sides(p.sides),
        send(Capacity(p.nodes.send.size(), p.sides.send.size())),
        recv(Capacity(p.nodes.recv.size(), p.sides.recv.size())),
        outgoing(transport != Transport::Host ? 0 : std::max(send.bytes / sizeof(double), p.periodicSize*maxVar*maxVar)),
        incoming(transport != Transport::Host ? 0 : std::max(recv.bytes / sizeof(double), p.periodicSize*maxVar*maxVar)),
        requests(std::max(nodes.sends.size() + nodes.receives.size(), sides.sends.size() + sides.receives.size())),
        scalar(p.active ? 1001 : 0) {
    if (!p.active) return;
    if (MPI_Comm_dup(MPI_Comm_f2c(p.communicator), &comm) != MPI_SUCCESS)
      throw std::runtime_error("Cannot create the NEMO halo communicator.");
#ifdef SU2_CUDA_NCCL
    if (transport == Transport::Nccl) {
      try {
        InitNccl();
      } catch (...) {
        if (nccl) ncclCommAbort(nccl);
        MPI_Comm_free(&comm);
        throw;
      }
    }
#endif
    const char* name = transport == Transport::Host ? "HOST" : transport == Transport::Direct ? "MPI_DIRECT" : "NCCL";
    std::printf("[CUDA_NEMO_MPI] transport=%s halo=%zu MUSCL_sides=%zu\n",
                name, p.nodes.recv.size(), p.sides.recv.size());
  }
  ~Halo() {
#ifdef SU2_CUDA_NCCL
    if (nccl) ncclCommDestroy(nccl);
#endif
    if (comm != MPI_COMM_NULL) {
      int finalized = 0;
      MPI_Finalized(&finalized);
      if (!finalized) MPI_Comm_free(&comm);
    }
  }
  void Points(double* field, unsigned width) { Exchange(nodes, field, field, width, 0); }
  void Columns(const double* field, double* ghosts, unsigned width, size_t owned) {
    Exchange(nodes, field, ghosts, width, owned);
  }
  void Sides(unsigned char* marks) { Exchange(sides, marks, marks, 1, 0); }

  void Reduce(double* values, unsigned n, MPI_Op op) {
    if (comm == MPI_COMM_NULL) return;
#ifdef SU2_CUDA_NCCL
    if (nccl) {
      const auto kind = op == MPI_SUM ? ncclSum : op == MPI_MAX ? ncclMax : ncclMin;
      CheckNccl(ncclAllReduce(values, values, n, ncclDouble, kind, nccl, nullptr));
      return;
    }
#endif
    const bool direct = transport == Transport::Direct;
    if (n > scalar.size()) throw std::runtime_error("NEMO collective scratch too small.");
    if (direct) {
      Check(cudaStreamSynchronize(nullptr), "MPI reduction readiness");
    } else {
      Check(cudaMemcpy(scalar.data(), values, n * sizeof(double), cudaMemcpyDeviceToHost), "MPI dot download");
    }
    if (MPI_Allreduce(MPI_IN_PLACE, direct ? values : scalar.data(), n, MPI_DOUBLE, op, comm) != MPI_SUCCESS)
      throw std::runtime_error("NEMO distributed reduction failed.");
    if (!direct)
      Check(cudaMemcpy(values, scalar.data(), n * sizeof(double), cudaMemcpyHostToDevice), "MPI dot upload");
  }
  bool Root() const {
    int rank = 0;
    if (comm != MPI_COMM_NULL) MPI_Comm_rank(comm, &rank);
    return rank == 0;
  }

  // Ritz vectors have arbitrary signs and complex phases. Compute them
  // once per distributed system, then apply identical transforms on all ranks.
  void Broadcast(unsigned& k, double* p, double* q, unsigned stride) {
    if (comm == MPI_COMM_NULL) return;
    if (MPI_Bcast(&k, 1, MPI_UNSIGNED, 0, comm) != MPI_SUCCESS)
      throw std::runtime_error("NEMO Ritz dimension broadcast failed.");
    if (!k) return;
    const auto n = k * stride;
#ifdef SU2_CUDA_NCCL
    if (nccl) {
      for (auto* a : {p, q}) CheckNccl(ncclBroadcast(a, a, n, ncclDouble, 0, nccl, nullptr));
      return;
    }
#endif
    const bool direct = transport == Transport::Direct;
    if (!direct && n > scalar.size()) scalar.resize(n);
    const bool root = Root();
    if (direct) Check(cudaStreamSynchronize(nullptr), "Ritz transform readiness");
    for (auto* a : {p, q}) {
      if (!direct && root) Check(cudaMemcpy(scalar.data(), a, n*sizeof(double), cudaMemcpyDeviceToHost), "Ritz download");
      if (MPI_Bcast(direct ? a : scalar.data(), n, MPI_DOUBLE, 0, comm) != MPI_SUCCESS)
        throw std::runtime_error("NEMO Ritz broadcast failed.");
      if (!direct && !root)
        Check(cudaMemcpy(a, scalar.data(), n*sizeof(double), cudaMemcpyHostToDevice), "Ritz upload");
    }
  }
  void Sum(double* values, unsigned n) { Reduce(values, n, MPI_SUM); }
  void Max(double* values, unsigned n) { Reduce(values, n, MPI_MAX); }
  void Min(double* values, unsigned n) { Reduce(values, n, MPI_MIN); }
};
#else
struct Halo {
  explicit Halo(const Distributed&) {}
  double* PeriodicExchange(const HaloPlan&, double* out, double*, unsigned) { return out; }
  void Points(double*, unsigned) {}
  void Columns(const double*, double*, unsigned, size_t) {}
  void Sides(unsigned char*) {}
  bool Root() const { return true; }
  void Broadcast(unsigned&, double*, double*, unsigned) {}
  void Sum(double*, unsigned) {}
  void Max(double*, unsigned) {}
  void Min(double*, unsigned) {}
};
#endif
