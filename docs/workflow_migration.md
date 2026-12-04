# Workflow Migration between OSRT-Based Workflow and TIDLRT-Based Workflow

This guide covers:

- **The recommended workflow path** for compiling and deploying models with TIDL today, from initial bring-up through to a low-overhead production deployment.
- **Migrating from the old `import`/`infer` config file based workflow** (as used directly in SDK, i.e. the `PC_dsp_test_dl_algo.out <config.txt>`) to the Open Source Runtime (OSRT) based workflow in `edgeai-tidl-tools`
- **Deploying OSRT-compiled artifacts to native TIDL-RT or OpenVX**, running a fully-offloaded model without overheads.

## Table of Contents

- [Recommended Workflow Path](#recommended-workflow-path)
- [Migrating from Import/Infer Configs to OSRT Workflow](#migrating-from-importinfer-configs-to-osrt-workflow)
- [Migrating from OSRT Artifacts to Bare-Bones TIDL-RT / OpenVX](#migrating-from-osrt-artifacts-to-bare-bones-tidl-rt--openvx)

## Recommended Workflow Path

STEP-1: **Compile the model via OSRT** (see [Model Compilation](./model_compilation.md)). The artifacts generated via compilation work the same regardless of where you run inference afterwards.

STEP-2: **Infer and benchmark via OSRT** (see [Model Inference](./model_inference.md)). This gets you a working, accuracy-validated model with the least effort.

STEP-3: **Move to native TIDL-RT or an OpenVX node for inference** (see [TIDLRT](./tidlrt.md)). This brings additional benefits like lower overhead, better performance, and safety-certifiable deployment. Moving to native TIDL-RT or an OpenVX node is only possible if the compiled model is fully supported/offloaded.


## Migrating from Import/Infer Configs to OSRT Workflow

### Import/Infer Configs Workflow

This is the older workflow, where models are compiled and run by invoking executables provided directly in the tidl_tools and the SDK (`tidl_model_import.out`, `PC_dsp_test_dl_algo.out`, and `TI_DEVICE_armv8_test_dl_algo_host_rt.out`) against a config file, rather than through a Python/C++ API.

1. **Import stage** — `./tidl_model_import.out <import_config.txt>` compiles the model using paths and options defined in `import_config.txt` and dumps the artifacts.
2. **Infer stage** — `./PC_dsp_test_dl_algo.out <infer_config.txt>` (inference on PC) or `./TI_DEVICE_armv8_test_dl_algo_host_rt.out <infer_config.txt>` (inference on target EVM) infers the model using paths and options defined in `infer_config.txt`.

Both stages are driven entirely by plain-text config files with one `key = value` pair per line — there is no programmatic API.

### OSRT Based Workflow

In the OSRT workflow, the same two stages exist, but are exposed as **Python/C++ APIs** through the standard runtime session objects, convenience classes, and APIs, instead of a config file. The model and inputs are passed directly to the runtime APIs (e.g. the model path and input tensors to `onnxruntime.InferenceSession`), rather than referenced by path in a config file. The compilation and inference options are passed as a standard map or dictionary instead of everything being consolidated in a single config file.

For the full, current option reference, see [Compilation Options](./model_compilation.md#compilation-options) and [Inference Options](./model_inference.md#inference-options).

### Steps to Migrate

1. **Read the model and input/calibration data paths from the import config** (`inputNetFile`, `inData`) and pass them directly to the OSRT runtime API instead — e.g. the model path to `onnxruntime.InferenceSession(...)`, and the input data loaded as a `numpy` array passed to `session.run(...)`.
2. **Drop the dimension/shape fields** (`inWidth`, `inHeight`, `inNumChannels`, `inDIM1`, `inDIM2`, etc.). These are not needed in OSRT — the runtime automatically detects the model's input dimensions from the model itself.
3. **Read the remaining import config options and translate each one to its OSRT `compile_options` equivalent** (see [Compilation Options](./model_compilation.md#compilation-options)) — e.g. `numParamBits`/`numFeatureBits` → `tensor_bits`, `numFrames` → `advanced_options:calibration_frames`, `quantParamsPrototxtFile` → `advanced_options:quant_params_proto_path`. Assemble these into a single dictonary.
4. **Read the infer config options and translate each one to its OSRT `infer_options` equivalent** (see [Inference Options](./model_inference.md#inference-options)) — e.g. `debugTraceLevel` → `debug_level`. `netBinFile`/`ioConfigFile` both collapse into a single `artifacts_folder` path. Assemble these into a second dictonary.
5. **Run compilation once** by invoking the runtime session with the `compile_options` dict and one or more calibration inputs, then **run inference** by invoking a session with the `infer_options` dictonary against the same `artifacts_folder`.

For a concrete, working reference of this, see [config.yaml](../runtimes/examples/python/basic_example/config.yaml) and the rest of the [basic example](../runtimes/examples/python/basic_example/).


## Migrating from OSRT Artifacts to Bare-Bones TIDL-RT / OpenVX

Once a model has been compiled through OSRT and is **fully offloaded** (see [Identifying Fully Offloaded Models](./model_compilation.md#identifying-fully-offloaded-models)), the resulting artifacts (`net.bin` and `io.bin`) can be consumed directly by native TIDL-RT or OpenVX, bypassing the OSRT flow entirely. This brings additional benefits, such as:

- **Lower overhead**
- **Better performance**
- **Smaller memory/binary footprint**
- **Safety-certifiable deployment**

This path — the TIDL-RT APIs and how to go one layer lower to raw TIDL OpenVX nodes — is already covered in full detail in **[TIDLRT](./tidlrt.md)**, including the architecture layering, the `TIDLRT_create`/`TIDLRT_invoke`/`TIDLRT_delete` API, buffer/tensor struct layouts, and OpenVX usage. Refer there for the complete walkthrough; the only migration-specific point to note here is that **the same artifacts produced by the OSRT compile are what you pass in** — no separate conversion step is needed, as long as the model is fully offloaded.
