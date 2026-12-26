// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Tests for the provider options has_user_compute_stream and user_compute_stream.
//
// A host function blocks the user stream while Run() is called, so the output value shows which stream the EP used:
// work submitted to the user stream waits for the block, work submitted to any other stream does not.
// The user stream is created with cudaStreamNonBlocking. Copies on the default stream would otherwise wait for it
// implicitly and hide a missing synchronization.

#include <gtest/gtest.h>
#include <onnx/onnx_pb.h>
#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

namespace {

constexpr size_t kNumElements = 6;
constexpr std::array<int64_t, 2> kShape = {3, 2};
using Values = std::array<float, kNumElements>;

constexpr Values kFirstInput = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
constexpr Values kFirstOutput = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
constexpr Values kSecondInput = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f};
constexpr Values kSecondOutput = {100.0f, 400.0f, 900.0f, 1600.0f, 2500.0f, 3600.0f};

// Both inputs have three non-zero values, so both runs of the NonZero model return six indices.
constexpr Values kFirstSparseInput = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
constexpr Values kSecondSparseInput = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
const std::vector<int64_t> kFirstIndices = {0, 0, 1, 0, 1, 0};
const std::vector<int64_t> kSecondIndices = {1, 2, 2, 1, 0, 1};

// Model with a single node Y = op_type(inputs...), where X is a float [3, 2] tensor. A dimension of -1 is symbolic.
std::string CreateModel(const char* op_type, const std::vector<const char*>& inputs, int output_type,
                        const std::vector<int64_t>& output_shape) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(8);
  model.add_opset_import()->set_version(13);
  auto* graph = model.mutable_graph();
  graph->set_name("graph");
  auto add_type = [](ONNX_NAMESPACE::ValueInfoProto* value, const char* name, int type,
                     const std::vector<int64_t>& shape) {
    value->set_name(name);
    auto* tensor_type = value->mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(type);
    for (auto dimension : shape) {
      auto* proto = tensor_type->mutable_shape()->add_dim();
      if (dimension < 0) {
        proto->set_dim_param("N");
      } else {
        proto->set_dim_value(dimension);
      }
    }
  };
  add_type(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kShape.begin(), kShape.end()});
  add_type(graph->add_output(), "Y", output_type, output_shape);
  auto* node = graph->add_node();
  node->set_name("node");
  node->set_op_type(op_type);
  for (const auto* input : inputs) node->add_input(input);
  node->add_output("Y");
  return model.SerializeAsString();
}

// Y = X * X (element-wise)
std::string CreateMulModel() {
  return CreateModel("Mul", {"X", "X"}, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kShape.begin(), kShape.end()});
}

// Y = NonZero(X), whose shape [2, N] depends on the values of X
std::string CreateNonZeroModel() {
  return CreateModel("NonZero", {"X"}, ONNX_NAMESPACE::TensorProto_DataType_INT64, {2, -1});
}

// Close() blocks a CUDA stream until Open() is called. The destructor opens the gate, so a failing test never leaves
// the stream blocked, and waits for the host function to return before its state is destroyed.
class StreamGate {
 public:
  explicit StreamGate(cudaStream_t stream) : stream_(stream), opened_(promise_.get_future()) {}
  ~StreamGate() {
    Open();
    cudaStreamSynchronize(stream_);
  }
  StreamGate(const StreamGate&) = delete;
  StreamGate& operator=(const StreamGate&) = delete;

  cudaError_t Close() { return cudaLaunchHostFunc(stream_, WaitUntilOpened, &opened_); }
  void Open() {
    if (!is_open_) {
      is_open_ = true;
      promise_.set_value();
    }
  }

 private:
  static void CUDART_CB WaitUntilOpened(void* opened) { static_cast<std::future<void>*>(opened)->wait(); }

  cudaStream_t stream_;
  std::promise<void> promise_;
  std::future<void> opened_;
  bool is_open_ = false;
};

// Calls run() on another thread while the gate is closed, opens the gate, then waits for run() to return.
// The wait is only an upper bound: it leaves a Run() that does not depend on the user stream the time to complete.
void RunWhileGateIsClosed(StreamGate& gate, const std::function<void()>& run) {
  auto done = std::async(std::launch::async, run);
  done.wait_for(std::chrono::seconds(1));
  gate.Open();
  done.get();
}

// GPU allocator that calls on_alloc before each allocation.
struct DeviceAllocator : OrtAllocator {
  explicit DeviceAllocator(const OrtMemoryInfo* memory_info) : OrtAllocator{}, info(memory_info) {
    version = ORT_API_VERSION;
    Alloc = [](OrtAllocator* self, size_t size) -> void* {
      auto& on_alloc = static_cast<DeviceAllocator*>(self)->on_alloc;
      if (on_alloc) on_alloc(size);
      void* buffer = nullptr;
      return cudaMalloc(&buffer, size) == cudaSuccess ? buffer : nullptr;
    };
    Free = [](OrtAllocator*, void* buffer) { cudaFree(buffer); };
    Info = [](const OrtAllocator* self) { return static_cast<const DeviceAllocator*>(self)->info; };
  }

  const OrtMemoryInfo* info;
  std::function<void(size_t)> on_alloc;
};

class UserComputeStreamTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* library_path = std::getenv("TRT_EP_LIBRARY_PATH");
    if (!library_path || !*library_path) GTEST_SKIP() << "TRT_EP_LIBRARY_PATH is not set";
    Ort::InitApi();
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "UserComputeStreamTest");
    env_->RegisterExecutionProviderLibrary("TRTPluginEP", std::filesystem::path(library_path).native());
    registered_ = true;
    for (const auto& device : env_->GetEpDevices()) {
      if (std::strcmp(device.EpName(), "TRTPluginEP") == 0 &&
          device.Device().Type() == OrtHardwareDeviceType_GPU) {
        devices_.push_back(device);
        break;
      }
    }
    if (devices_.empty()) GTEST_SKIP() << "No TensorRT GPU device discovered";
    ASSERT_EQ(cudaStreamCreateWithFlags(&user_stream_, cudaStreamNonBlocking), cudaSuccess);
    for (void** buffer : {&input_, &next_input_, &output_}) {
      ASSERT_EQ(cudaMalloc(buffer, sizeof(Values)), cudaSuccess);
    }
  }

  void TearDown() override {
    for (void* buffer : {input_, next_input_, output_}) {
      if (buffer) {
        EXPECT_EQ(cudaFree(buffer), cudaSuccess);
      }
    }
    // The EP borrows the user stream. It must still be valid after the session is released.
    if (user_stream_) {
      EXPECT_EQ(cudaStreamSynchronize(user_stream_), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(user_stream_), cudaSuccess);
    }
    if (allocator_) {
      EXPECT_TRUE(Ort::Status(Ort::GetApi().UnregisterAllocator(*env_, allocator_->info)).IsOK());
    }
    devices_.clear();
    if (registered_) env_->UnregisterExecutionProviderLibrary("TRTPluginEP");
    env_.reset();
    if (!context_path_.empty()) std::filesystem::remove(context_path_);
  }

  Ort::SessionOptions MakeOptions(std::unordered_map<std::string, std::string> provider_options) {
    Ort::SessionOptions options;
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options.AppendExecutionProvider_V2(*env_, devices_, provider_options);
    return options;
  }

  Ort::SessionOptions MakeUserStreamOptions(std::unordered_map<std::string, std::string> provider_options = {}) {
    provider_options["has_user_compute_stream"] = "1";
    provider_options["user_compute_stream"] = std::to_string(reinterpret_cast<std::uintptr_t>(user_stream_));
    return MakeOptions(provider_options);
  }

  // Compiles the model once without a user stream and saves it as an EPContext model with an embedded engine.
  void GenerateContextModel(const std::string& model) {
    const auto seed = std::chrono::steady_clock::now().time_since_epoch().count();
    context_path_ = std::filesystem::temp_directory_path() / ("trt_user_stream_" + std::to_string(seed) + ".onnx");
    auto options = MakeOptions({});
    options.AddConfigEntry("ep.context_enable", "1");
    options.AddConfigEntry("ep.context_embed_mode", "1");
    options.AddConfigEntry("ep.context_file_path", context_path_.string().c_str());
    Ort::Session session(*env_, model.data(), model.size(), options);
    ASSERT_TRUE(std::filesystem::exists(context_path_));
  }

  void CopyToDevice(void* destination, const Values& values) {
    ASSERT_EQ(cudaMemcpyAsync(destination, values.data(), sizeof(Values), cudaMemcpyHostToDevice, user_stream_),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(user_stream_), cudaSuccess);
  }

  void CheckDeviceOutput(const Values& expected) {
    ASSERT_EQ(cudaStreamSynchronize(user_stream_), cudaSuccess);
    Values values{};
    ASSERT_EQ(cudaMemcpyAsync(values.data(), output_, sizeof(Values), cudaMemcpyDeviceToHost, user_stream_),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(user_stream_), cudaSuccess);
    EXPECT_EQ(values, expected);
  }

  // The input of the second run is written by a copy submitted to the user stream and not completed when Run() is
  // called. The output only matches it if the inference is ordered after this copy.
  void CheckInferenceFollowsUserStream(Ort::Session& session) {
    const auto memory = devices_.front().GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
    auto input = Ort::Value::CreateTensor(memory, static_cast<float*>(input_), kNumElements, kShape.data(),
                                          kShape.size());
    auto output = Ort::Value::CreateTensor(memory, static_cast<float*>(output_), kNumElements, kShape.data(),
                                           kShape.size());
    Ort::IoBinding binding(session);
    binding.BindInput("X", input);
    binding.BindOutput("Y", output);

    // Complete a first run, so that the second one only depends on the streams.
    ASSERT_NO_FATAL_FAILURE(CopyToDevice(input_, kFirstInput));
    ASSERT_NO_FATAL_FAILURE(CopyToDevice(next_input_, kSecondInput));
    session.Run(Ort::RunOptions{nullptr}, binding);
    ASSERT_NO_FATAL_FAILURE(CheckDeviceOutput(kFirstOutput));

    StreamGate gate(user_stream_);
    ASSERT_EQ(gate.Close(), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(input_, next_input_, sizeof(Values), cudaMemcpyDeviceToDevice, user_stream_),
              cudaSuccess);
    RunWhileGateIsClosed(gate, [&] { session.Run(Ort::RunOptions{nullptr}, binding); });
    CheckDeviceOutput(kSecondOutput);
  }

  std::vector<Ort::Value> RunWithCpuTensors(Ort::Session& session, Values input_values) {
    auto cpu_memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor(cpu_memory, input_values.data(), kNumElements, kShape.data(), kShape.size());
    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    return session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
  }

  Values RunOnCpuTensors(Ort::Session& session, const Values& input_values) {
    const auto outputs = RunWithCpuTensors(session, input_values);
    Values output_values{};
    std::memcpy(output_values.data(), outputs.at(0).GetTensorData<float>(), sizeof(Values));
    return output_values;
  }

  std::vector<int64_t> RunNonZeroOnCpuTensors(Ort::Session& session, const Values& input_values) {
    const auto outputs = RunWithCpuTensors(session, input_values);
    const auto* indices = outputs.at(0).GetTensorData<int64_t>();
    return {indices, indices + outputs.at(0).GetTensorTypeAndShapeInfo().GetElementCount()};
  }

  std::unique_ptr<Ort::Env> env_;
  std::vector<Ort::ConstEpDevice> devices_;
  bool registered_ = false;
  std::filesystem::path context_path_;
  std::unique_ptr<DeviceAllocator> allocator_;
  cudaStream_t user_stream_ = nullptr;
  void* input_ = nullptr;
  void* next_input_ = nullptr;
  void* output_ = nullptr;
};

TEST_F(UserComputeStreamTest, CompiledModelRunsOnUserStream) {
  const auto model = CreateMulModel();
  Ort::Session session(*env_, model.data(), model.size(), MakeUserStreamOptions());
  CheckInferenceFollowsUserStream(session);
}

TEST_F(UserComputeStreamTest, EPContextModelRunsOnUserStream) {
  ASSERT_NO_FATAL_FAILURE(GenerateContextModel(CreateMulModel()));
  Ort::Session session(*env_, context_path_.c_str(), MakeUserStreamOptions());
  CheckInferenceFollowsUserStream(session);
}

// ORT copies the outputs to CPU before Run() returns, and the EP does this copy on the default stream.
// The inference must be complete by then, although the default stream does not wait for the user stream.
TEST_F(UserComputeStreamTest, CpuOutputsAreCompleteWhenRunReturns) {
  const auto model = CreateMulModel();
  Ort::Session session(*env_, model.data(), model.size(), MakeUserStreamOptions());
  ASSERT_EQ(RunOnCpuTensors(session, kFirstInput), kFirstOutput);

  Values output{};
  StreamGate gate(user_stream_);
  ASSERT_EQ(gate.Close(), cudaSuccess);
  RunWhileGateIsClosed(gate, [&] { output = RunOnCpuTensors(session, kSecondInput); });
  EXPECT_EQ(output, kSecondOutput);
}

// With CUDA graph enabled, the EP does not synchronize the stream after the inference of the warm-up run, which is the
// first run. The engine of an EPContext model is loaded with the session, so this run does not build anything.
TEST_F(UserComputeStreamTest, EPContextCpuOutputsAreCompleteInCudaGraphWarmUpRun) {
  ASSERT_NO_FATAL_FAILURE(GenerateContextModel(CreateMulModel()));
  Ort::Session session(*env_, context_path_.c_str(), MakeUserStreamOptions({{"trt_cuda_graph_enable", "1"}}));

  Values output{};
  StreamGate gate(user_stream_);
  ASSERT_EQ(gate.Close(), cudaSuccess);
  RunWhileGateIsClosed(gate, [&] { output = RunOnCpuTensors(session, kFirstInput); });
  EXPECT_EQ(output, kFirstOutput);
}

// When the output shape depends on the data, the EP copies the output after it has synchronized the inference. ORT
// allocates the output between the two, so this is where the gate is closed: it only holds the copy.
TEST_F(UserComputeStreamTest, EPContextCpuOutputsWithDataDependentShapeAreComplete) {
  ASSERT_NO_FATAL_FAILURE(GenerateContextModel(CreateNonZeroModel()));
  allocator_ = std::make_unique<DeviceAllocator>(devices_.front().GetMemoryInfo(OrtDeviceMemoryType_DEFAULT));
  env_->RegisterAllocator(allocator_.get());
  auto options = MakeUserStreamOptions();
  options.AddConfigEntry("session.use_env_allocators", "1");
  Ort::Session session(*env_, context_path_.c_str(), options);
  EXPECT_EQ(RunNonZeroOnCpuTensors(session, kFirstSparseInput), kFirstIndices);

  std::vector<int64_t> output;
  StreamGate gate(user_stream_);
  cudaError_t gate_status = cudaErrorNotReady;
  allocator_->on_alloc = [&](size_t size) {
    if (size == kSecondIndices.size() * sizeof(int64_t)) gate_status = gate.Close();
  };
  RunWhileGateIsClosed(gate, [&] { output = RunNonZeroOnCpuTensors(session, kSecondSparseInput); });
  allocator_->on_alloc = nullptr;
  EXPECT_EQ(gate_status, cudaSuccess);
  EXPECT_EQ(output, kSecondIndices);
}

}  // namespace
