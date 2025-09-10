use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    tensor::{backend::Backend, Tensor, activation::softmax},
};

// Simple feedforward model for demonstration
#[derive(Module, Debug)]
pub struct SimpleModel<B: Backend> {
    hidden1: Linear<B>,
    hidden2: Linear<B>,
    output: Linear<B>,
    activation: Relu,
}

#[derive(Config, Debug)]
pub struct SimpleModelConfig {
    pub input_size: usize,
    pub hidden_size: usize,
    pub output_size: usize,
}

// Larger model for performance benchmarking
#[derive(Module, Debug)]
pub struct LargeModel<B: Backend> {
    layer1: Linear<B>,
    layer2: Linear<B>,
    layer3: Linear<B>,
    layer4: Linear<B>,
    layer5: Linear<B>,
    layer6: Linear<B>,
    output: Linear<B>,
    activation: Relu,
}

#[derive(Config, Debug)]
pub struct LargeModelConfig {
    pub input_size: usize,
    pub hidden_size: usize,
    pub output_size: usize,
}

impl LargeModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> LargeModel<B> {
        LargeModel {
            layer1: LinearConfig::new(self.input_size, self.hidden_size).init(device),
            layer2: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            layer3: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            layer4: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            layer5: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            layer6: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            output: LinearConfig::new(self.hidden_size, self.output_size).init(device),
            activation: Relu::new(),
        }
    }
}

impl<B: Backend> LargeModel<B> {
    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.layer1.forward(input);
        let x = self.activation.forward(x);
        let x = self.layer2.forward(x);
        let x = self.activation.forward(x);
        let x = self.layer3.forward(x);
        let x = self.activation.forward(x);
        let x = self.layer4.forward(x);
        let x = self.activation.forward(x);
        let x = self.layer5.forward(x);
        let x = self.activation.forward(x);
        let x = self.layer6.forward(x);
        let x = self.activation.forward(x);
        self.output.forward(x)
    }
}

impl SimpleModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> SimpleModel<B> {
        SimpleModel {
            hidden1: LinearConfig::new(self.input_size, self.hidden_size).init(device),
            hidden2: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            output: LinearConfig::new(self.hidden_size, self.output_size).init(device),
            activation: Relu::new(),
        }
    }
}

impl<B: Backend> SimpleModel<B> {
    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.hidden1.forward(input);
        let x = self.activation.forward(x);
        let x = self.hidden2.forward(x);
        let x = self.activation.forward(x);
        self.output.forward(x)
    }
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
use burn::{
    backend::{NdArray, wgpu::{WebGpu, WgpuDevice, graphics::AutoGraphicsApi, init_setup_async}},
    prelude::*,
};

// Simple test function that doesn't use WebGPU
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn test_wasm() -> String {
    "WASM module loaded successfully!".to_string()
}

// Simplified inference function without WebGPU for testing
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn simple_compute(input: Vec<f32>) -> Vec<f32> {
    // Just do a simple computation without GPU
    input.iter().map(|x| x * 2.0 + 1.0).collect()
}

// Global flag to track WebGPU initialization
#[cfg(target_arch = "wasm32")]
static mut WEBGPU_INITIALIZED: bool = false;

// WebGPU backend initialization matching Burn web example
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init_webgpu_backend() -> Result<(), JsValue> {
    use web_sys::console;
    
    unsafe {
        if WEBGPU_INITIALIZED {
            console::log_1(&"✅ WebGPU already initialized, skipping...".into());
            return Ok(());
        }
    }
    
    console::log_1(&"🚀 Initializing WebGPU backend...".into());
    
    let device = WgpuDevice::default();
    init_setup_async::<AutoGraphicsApi>(&device, Default::default()).await;
    
    unsafe {
        WEBGPU_INITIALIZED = true;
    }
    
    console::log_1(&"✅ WebGPU backend initialized successfully".into());
    Ok(())
}

// NdArray-based inference (reliable fallback for WASM)
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn run_model_wasm(input: Vec<f32>, input_size: usize) -> Result<Vec<f32>, JsValue> {
    use web_sys::console;
    
    console::log_1(&"🔥 Starting Burn model inference with NdArray backend...".into());
    
    if input.is_empty() || input_size == 0 {
        console::log_1(&"❌ Invalid input detected".into());
        return Err(JsError::new("Invalid input: empty or zero size").into());
    }
    
    let batch_size = input.len() / input_size;
    console::log_1(&format!("📊 Processing batch_size: {}, input_size: {}", batch_size, input_size).into());
    
    if input.len() % input_size != 0 {
        console::log_1(&"❌ Input dimension mismatch".into());
        return Err(JsError::new(&format!(
            "Input length {} is not divisible by input_size {}",
            input.len(), input_size
        )).into());
    }
    
    // Use NdArray backend (reliable in WASM)
    let device = Default::default();
    
    // Create model configuration
    let config = SimpleModelConfig {
        input_size,
        hidden_size: 128,
        output_size: 64,
    };
    
    console::log_1(&format!("🏗️ Creating model: {}→{}→{} (NdArray backend)", config.input_size, config.hidden_size, config.output_size).into());
    
    // Initialize the model with NdArray backend
    let model = config.init::<NdArray<f32>>(&device);
    console::log_1(&"✅ Model created successfully".into());
    
    console::log_1(&"📥 Creating input tensor...".into());
    
    // Use from_floats with NdArray backend (should work reliably)
    let input_tensor = Tensor::<NdArray<f32>, 1>::from_floats(input.as_slice(), &device)
        .reshape([batch_size, input_size]);
    
    console::log_1(&format!("📊 Input tensor shape: [{}, {}]", batch_size, input_size).into());
    
    console::log_1(&"⚡ Running forward pass...".into());
    
    // Run inference
    let output = model.forward(input_tensor);
    
    console::log_1(&"📤 Converting output to probabilities...".into());
    
    // Apply softmax to get probabilities
    let probabilities = softmax(output, 1);
    
    console::log_1(&"📥 Extracting results...".into());
    
    // Extract data (NdArray should handle this without async issues)
    let result = probabilities
        .into_data()
        .convert::<f32>()
        .to_vec()
        .unwrap();
    
    console::log_1(&format!("✅ Inference complete! Output shape: [{}, {}]", batch_size, config.output_size).into());
    console::log_1(&format!("📊 Sample probabilities: [{:.4}, {:.4}, {:.4}]", 
        result.get(0).unwrap_or(&0.0), 
        result.get(1).unwrap_or(&0.0), 
        result.get(2).unwrap_or(&0.0)
    ).into());
    
    Ok(result)
}

// WebGPU-based inference (advanced, may have WASM issues)
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn run_model_webgpu_wasm(input: Vec<f32>, input_size: usize) -> Result<Vec<f32>, JsValue> {
    use web_sys::console;
    
    console::log_1(&"🚀 Starting Burn model inference with WebGPU backend...".into());
    
    if input.is_empty() || input_size == 0 {
        console::log_1(&"❌ Invalid input detected".into());
        return Err(JsError::new("Invalid input: empty or zero size").into());
    }
    
    let batch_size = input.len() / input_size;
    console::log_1(&format!("📊 Processing batch_size: {}, input_size: {}", batch_size, input_size).into());
    
    if input.len() % input_size != 0 {
        console::log_1(&"❌ Input dimension mismatch".into());
        return Err(JsError::new(&format!(
            "Input length {} is not divisible by input_size {}",
            input.len(), input_size
        )).into());
    }
    
    // Use WebGPU device (should be already initialized)
    console::log_1(&"🚀 Using WebGPU device...".into());
    let device = WgpuDevice::default();
    
    // Create model configuration
    let config = SimpleModelConfig {
        input_size,
        hidden_size: 128,
        output_size: 64,
    };
    
    console::log_1(&format!("🏗️ Creating model: {}→{}→{} (WebGPU backend)", config.input_size, config.hidden_size, config.output_size).into());
    
    // Initialize the model with WebGPU backend
    let model = config.init::<WebGpu<f32, i32>>(&device);
    console::log_1(&"✅ Model created successfully".into());
    
    console::log_1(&"📥 Creating input tensor...".into());
    
    // Use from_floats with WebGPU backend
    let input_tensor = Tensor::<WebGpu<f32, i32>, 1>::from_floats(input.as_slice(), &device)
        .reshape([batch_size, input_size]);
    
    console::log_1(&format!("📊 Input tensor shape: [{}, {}]", batch_size, input_size).into());
    
    console::log_1(&"⚡ Running forward pass...".into());
    
    // Run inference
    let output = model.forward(input_tensor);
    
    console::log_1(&"📤 Converting output to probabilities...".into());
    
    // Apply softmax to get probabilities
    let probabilities = softmax(output, 1);
    
    console::log_1(&"📥 Extracting results using async...".into());
    
    // Use async data extraction for WebGPU
    let result = probabilities
        .into_data_async()
        .await
        .convert::<f32>()
        .to_vec()
        .unwrap();
    
    console::log_1(&format!("✅ WebGPU inference complete! Output shape: [{}, {}]", batch_size, config.output_size).into());
    console::log_1(&format!("📊 Sample probabilities: [{:.4}, {:.4}, {:.4}]", 
        result.get(0).unwrap_or(&0.0), 
        result.get(1).unwrap_or(&0.0), 
        result.get(2).unwrap_or(&0.0)
    ).into());
    
    Ok(result)
}

// Performance benchmark with large model (NdArray)
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn benchmark_large_model_ndarray(
    input_size: usize, 
    hidden_size: usize, 
    batch_size: usize, 
    num_iterations: usize
) -> Result<f64, JsValue> {
    use web_sys::console;
    
    let window = web_sys::window().unwrap();
    let performance = window.performance().unwrap();
    
    console::log_1(&format!("🚀 Benchmarking Large Model (NdArray): {}→{}→{}, {} iterations", 
        input_size, hidden_size, hidden_size, num_iterations).into());
    
    // Use NdArray backend
    let device = Default::default();
    
    // Create large model configuration
    let config = LargeModelConfig {
        input_size,
        hidden_size,
        output_size: 128,
    };
    
    console::log_1(&"🏗️ Creating large model (6 layers)...".into());
    let model = config.init::<NdArray<f32>>(&device);
    console::log_1(&"✅ Large model created".into());
    
    // Create input data
    let input_data: Vec<f32> = (0..batch_size * input_size)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();
    
    let input_tensor = Tensor::<NdArray<f32>, 1>::from_floats(input_data.as_slice(), &device)
        .reshape([batch_size, input_size]);
    
    console::log_1(&"⚡ Starting benchmark...".into());
    
    // Warm up (1 iteration)
    let _ = model.forward(input_tensor.clone());
    
    // Benchmark
    let start_time = performance.now();
    
    for i in 0..num_iterations {
        let output = model.forward(input_tensor.clone());
        let probabilities = softmax(output, 1);
        
        // Force computation to complete
        let _result: Vec<f32> = probabilities.into_data().convert::<f32>().to_vec().unwrap();
        
        if (i + 1) % 10 == 0 {
            console::log_1(&format!("Completed {} iterations", i + 1).into());
        }
    }
    
    let end_time = performance.now();
    let total_time = end_time - start_time;
    let avg_time = total_time / num_iterations as f64;
    
    console::log_1(&format!("✅ NdArray Benchmark Complete: {:.2}ms total, {:.2}ms avg", 
        total_time, avg_time).into());
    
    Ok(avg_time)
}

// Performance benchmark with large model (WebGPU)
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn benchmark_large_model_webgpu(
    input_size: usize, 
    hidden_size: usize, 
    batch_size: usize, 
    num_iterations: usize
) -> Result<f64, JsValue> {
    use web_sys::console;
    
    let window = web_sys::window().unwrap();
    let performance = window.performance().unwrap();
    
    console::log_1(&format!("🚀 Benchmarking Large Model (WebGPU): {}→{}→{}, {} iterations", 
        input_size, hidden_size, hidden_size, num_iterations).into());
    
    // Use WebGPU device
    let device = WgpuDevice::default();
    
    // Create large model configuration
    let config = LargeModelConfig {
        input_size,
        hidden_size,
        output_size: 128,
    };
    
    console::log_1(&"🏗️ Creating large WebGPU model (6 layers)...".into());
    let model = config.init::<WebGpu<f32, i32>>(&device);
    console::log_1(&"✅ Large WebGPU model created".into());
    
    // Create input data
    let input_data: Vec<f32> = (0..batch_size * input_size)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();
    
    let input_tensor = Tensor::<WebGpu<f32, i32>, 1>::from_floats(input_data.as_slice(), &device)
        .reshape([batch_size, input_size]);
    
    console::log_1(&"⚡ Starting WebGPU benchmark...".into());
    
    // Warm up (3 iterations for GPU)
    for _ in 0..3 {
        let output = model.forward(input_tensor.clone());
        let probabilities = softmax(output, 1);
        let _: Vec<f32> = probabilities.into_data_async().await.convert::<f32>().to_vec().unwrap();
    }
    
    console::log_1(&"🔥 Warmup complete, starting timed benchmark...".into());
    
    // Benchmark
    let start_time = performance.now();
    
    for i in 0..num_iterations {
        let output = model.forward(input_tensor.clone());
        let probabilities = softmax(output, 1);
        
        // Force computation to complete asynchronously
        let _result: Vec<f32> = probabilities.into_data_async().await.convert::<f32>().to_vec().unwrap();
        
        if (i + 1) % 10 == 0 {
            console::log_1(&format!("Completed {} WebGPU iterations", i + 1).into());
        }
    }
    
    let end_time = performance.now();
    let total_time = end_time - start_time;
    let avg_time = total_time / num_iterations as f64;
    
    console::log_1(&format!("✅ WebGPU Benchmark Complete: {:.2}ms total, {:.2}ms avg", 
        total_time, avg_time).into());
    
    Ok(avg_time)
}

// Legacy compatibility function
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init_webgpu() -> Result<bool, JsValue> {
    match init_webgpu_backend().await {
        Ok(_) => Ok(true),
        Err(e) => Err(e)
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn init_panic_hook() {
    // Set panic hook for better error messages in browser console
    console_error_panic_hook::set_once();
}