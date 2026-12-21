#include "liger_cute/detail/remote_ring.cuh"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {

void check_cuda(cudaError_t status) {
	if (status != cudaSuccess) {
		throw std::runtime_error(cudaGetErrorString(status));
	}
}

__global__ void exchange(
		float* source,
		float* inbox,
		std::uint64_t* ready,
		std::uint64_t* consumed,
		int* errors,
		int count,
		int rank,
		int world_size) {
	using namespace liger_cute::detail;
	int lane = remote_ring_lane();
	int previous = remote_ring_previous_rank(rank, world_size);
	int next = remote_ring_next_rank(rank, world_size);
	for (int round = 1; round <= 64; ++round) {
		int slot = (round - 1) % 2;
		if (round > 2) {
			remote_ring_wait_warp(consumed + slot, round - 2, lane);
		}
		for (int i = lane; i < count; i += 32) {
			source[i] = static_cast<float>(rank * 1000000 + round * 8192 + i);
		}
		__syncwarp();
		remote_ring_put_warp(
			inbox + slot * count, source, count, ready + slot, round, next);
		remote_ring_wait_warp(ready + slot, round, lane);
		for (int i = lane; i < count; i += 32) {
			float expected =
				static_cast<float>(previous * 1000000 + round * 8192 + i);
			if (inbox[slot * count + i] != expected) {
				atomicAdd(errors, 1);
			}
		}
		__syncwarp();
		remote_ring_signal_warp(consumed + slot, round, previous, lane);
	}
	remote_ring_wait_warp(consumed, 63, lane);
	remote_ring_wait_warp(consumed + 1, 64, lane);
}

}  // namespace

extern "C" std::size_t remote_ring_uid_size() {
	return sizeof(nvshmemx_uniqueid_t);
}

extern "C" int remote_ring_get_uid(void* output) {
	nvshmemx_uniqueid_t uid = NVSHMEMX_UNIQUEID_INITIALIZER;
	int status = nvshmemx_get_uniqueid(&uid);
	std::memcpy(output, &uid, sizeof(uid));
	return status;
}

extern "C" int remote_ring_test(
		const void* unique_id,
		int rank,
		int world_size,
		int count,
		int capture) {
	try {
		check_cuda(cudaSetDevice(rank));
		nvshmemx_uniqueid_t uid = NVSHMEMX_UNIQUEID_INITIALIZER;
		std::memcpy(&uid, unique_id, sizeof(uid));
		nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
		if (nvshmemx_set_attr_uniqueid_args(rank, world_size, &uid, &attr) != 0 ||
			nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr) != 0) {
			return -1;
		}
		auto* source = static_cast<float*>(nvshmem_malloc(count * sizeof(float)));
		auto* inbox = static_cast<float*>(nvshmem_malloc(2 * count * sizeof(float)));
		auto* ready = static_cast<std::uint64_t*>(
			nvshmem_malloc(2 * sizeof(std::uint64_t)));
		auto* consumed = static_cast<std::uint64_t*>(
			nvshmem_malloc(2 * sizeof(std::uint64_t)));
		if (!source || !inbox || !ready || !consumed) {
			throw std::runtime_error("symmetric allocation failed");
		}
		int* errors = nullptr;
		check_cuda(cudaMalloc(&errors, sizeof(int)));
		cudaStream_t stream;
		check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
		auto enqueue = [&]() {
			check_cuda(cudaMemsetAsync(ready, 0, 2 * sizeof(std::uint64_t), stream));
			check_cuda(cudaMemsetAsync(consumed, 0, 2 * sizeof(std::uint64_t), stream));
			check_cuda(cudaMemsetAsync(errors, 0, sizeof(int), stream));
			nvshmemx_barrier_all_on_stream(stream);
			exchange<<<1, 32, 0, stream>>>(
				source, inbox, ready, consumed, errors, count, rank, world_size);
			check_cuda(cudaGetLastError());
			nvshmemx_barrier_all_on_stream(stream);
		};
		int total_errors = 0;
		auto collect = [&]() {
			check_cuda(cudaStreamSynchronize(stream));
			int result = 0;
			check_cuda(cudaMemcpy(&result, errors, sizeof(int), cudaMemcpyDeviceToHost));
			total_errors += result;
		};
		enqueue();
		collect();
		if (capture) {
			cudaGraph_t graph;
			cudaGraphExec_t executable;
			check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
			enqueue();
			check_cuda(cudaStreamEndCapture(stream, &graph));
			check_cuda(cudaGraphInstantiate(&executable, graph, 0));
			for (int replay = 0; replay < 3; ++replay) {
				check_cuda(cudaGraphLaunch(executable, stream));
				collect();
			}
			check_cuda(cudaGraphExecDestroy(executable));
			check_cuda(cudaGraphDestroy(graph));
		}
		nvshmem_barrier_all();
		check_cuda(cudaStreamDestroy(stream));
		check_cuda(cudaFree(errors));
		nvshmem_free(consumed);
		nvshmem_free(ready);
		nvshmem_free(inbox);
		nvshmem_free(source);
		nvshmem_finalize();
		return total_errors;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
		return -1;
	}
}
