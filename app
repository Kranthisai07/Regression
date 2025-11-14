let session;

async function loadModel() {
    try {
        session = await ort.InferenceSession.create('regression_model.onnx');
        console.log('Model loaded successfully');
    } catch (e) {
        console.error('Failed to load model:', e);
    }
}

async function predict() {
    // Get input values
    const input1 = parseFloat(document.getElementById('feature1').value);
    const input2 = parseFloat(document.getElementById('feature2').value);
    // Add more features as needed
    
    // Prepare input tensor
    const inputTensor = new ort.Tensor('float32', 
        [input1, input2, /* other features */], 
        [1, num_features]
    );
    
    // Run inference
    const feeds = {input: inputTensor};
    const results = await session.run(feeds);
    
    // Display output
    const output = results.output.data[0];
    document.getElementById('output').innerHTML = `Prediction: ${output}`;
}

window.onload = loadModel;
