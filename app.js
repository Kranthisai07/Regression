const state = {
    metadata: null,
    sessions: {},
    activeTask: "regression",
    isPredicting: false,
};

const METRIC_COLUMNS = {
    regression: [
        { key: "mse", label: "MSE" },
        { key: "mae", label: "MAE" },
        { key: "r2", label: "R^2" },
    ],
    classification: [
        { key: "accuracy", label: "Accuracy" },
        { key: "f1_macro", label: "F1 (macro)" },
        { key: "f1_weighted", label: "F1 (weighted)" },
    ],
};

function getFeatureInputId(taskKey, featureId) {
    return `${taskKey}-${featureId}`;
}

function updateStatus(message, isError = false) {
    const statusEl = document.getElementById("status");
    statusEl.textContent = message;
    statusEl.classList.toggle("error", Boolean(isError));
}

async function ensureSession(taskKey) {
    if (!state.sessions[taskKey]) {
        const modelPath = state.metadata[taskKey].modelPath;
        state.sessions[taskKey] = await ort.InferenceSession.create(modelPath);
    }
    return state.sessions[taskKey];
}

function renderSummary(meta) {
    const summaryEl = document.getElementById("dataset-summary");
    summaryEl.innerHTML = `
        <div class="callout">
            <p><strong>Dataset:</strong> ${meta.dataset}</p>
            <p><strong>Target:</strong> ${meta.target}</p>
            <p><strong>Best PyTorch model:</strong> ${meta.bestModel}</p>
        </div>
    `;
}

function renderInputs(taskKey, meta) {
    const container = document.getElementById("feature-inputs");
    container.innerHTML = "";
    meta.featureMetadata.forEach((feature) => {
        const wrapper = document.createElement("div");
        wrapper.className = "input-field";

        const label = document.createElement("label");
        label.htmlFor = getFeatureInputId(taskKey, feature.id);
        label.textContent = feature.label;

        const input = document.createElement("input");
        input.type = "number";
        input.step = "any";
        input.placeholder = feature.placeholder || "";
        input.id = getFeatureInputId(taskKey, feature.id);
        if (feature.min !== undefined) input.min = feature.min;
        if (feature.max !== undefined) input.max = feature.max;

        const hint = document.createElement("small");
        hint.textContent = feature.description;

        wrapper.appendChild(label);
        wrapper.appendChild(input);
        wrapper.appendChild(hint);
        container.appendChild(wrapper);
    });
}

function renderMetrics(meta) {
    const metricsEl = document.getElementById("metrics-table");
    metricsEl.innerHTML = "";
    const table = document.createElement("table");
    const headerRow = document.createElement("tr");
    headerRow.innerHTML =
        "<th>Model</th>" +
        METRIC_COLUMNS[meta.task]
            .map((column) => `<th>${column.label}</th>`)
            .join("");
    table.appendChild(headerRow);

    meta.metrics.forEach((entry) => {
        const row = document.createElement("tr");
        const cells = [
            `<td>${entry.model}</td>`,
            ...METRIC_COLUMNS[meta.task].map((column) => {
                const value = entry.metrics[column.key];
                const formatted =
                    typeof value === "number" ? value.toFixed(3) : value;
                return `<td>${formatted}</td>`;
            }),
        ];
        row.innerHTML = cells.join("");
        table.appendChild(row);
    });

    metricsEl.appendChild(table);
}

function collectInputValues(meta, taskKey) {
    const values = [];
    const missing = [];
    meta.featureMetadata.forEach((feature) => {
        const input = document.getElementById(
            getFeatureInputId(taskKey, feature.id)
        );
        const value = parseFloat(input.value);
        if (Number.isNaN(value)) {
            missing.push(feature.label);
        } else {
            values.push(value);
        }
    });
    return { values, missing };
}

const currencyFormatter = new Intl.NumberFormat(undefined, {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
});

function softmax(logits) {
    const maxLogit = Math.max(...logits);
    const exps = logits.map((logit) => Math.exp(logit - maxLogit));
    const sum = exps.reduce((acc, value) => acc + value, 0);
    return exps.map((value) => value / sum);
}

function renderRegressionOutput(value) {
    const outputEl = document.getElementById("output");
    const dollars = value * 100000;
    outputEl.innerHTML = `
        Predicted median house value: <strong>${value.toFixed(
            3
        )} x $100k = ${currencyFormatter.format(dollars)}</strong>
    `;
    document.getElementById("probability-output").innerHTML = "";
}

function renderClassificationOutput(meta, probabilities) {
    const bestIndex = probabilities.indexOf(Math.max(...probabilities));
    const label = meta.classLabels[bestIndex] || `Class ${bestIndex}`;
    const confidence = (probabilities[bestIndex] * 100).toFixed(1);

    const outputEl = document.getElementById("output");
    outputEl.innerHTML = `Predicted class: <strong>${label}</strong> (${confidence}% confidence)`;

    const listItems = probabilities
        .map(
            (prob, idx) =>
                `<li><strong>${meta.classLabels[idx]}:</strong> ${(prob * 100).toFixed(
                    1
                )}%</li>`
        )
        .join("");
    document.getElementById(
        "probability-output"
    ).innerHTML = `<ul id="probability-list">${listItems}</ul>`;
}

async function predict() {
    if (state.isPredicting) return;
    const taskKey = state.activeTask;
    const meta = state.metadata[taskKey];
    const session = await ensureSession(taskKey);

    const { values, missing } = collectInputValues(meta, taskKey);
    if (missing.length) {
        updateStatus(`Please fill: ${missing.join(", ")}`, true);
        return;
    }

    const predictButton = document.getElementById("predict-btn");
    state.isPredicting = true;
    predictButton.disabled = true;
    updateStatus("Running inference...");

    try {
        const tensor = new ort.Tensor(
            "float32",
            Float32Array.from(values),
            [1, values.length]
        );
        const results = await session.run({ input: tensor });
        const outputData = Array.from(results.output.data);

        if (meta.task === "regression") {
            renderRegressionOutput(outputData[0]);
        } else {
            const probabilities = softmax(outputData);
            renderClassificationOutput(meta, probabilities);
        }
        updateStatus(
            `Prediction complete with ${meta.bestModel} (${meta.dataset}).`
        );
    } catch (error) {
        console.error("Prediction error", error);
        updateStatus("Prediction failed. Check console for details.", true);
    } finally {
        state.isPredicting = false;
        predictButton.disabled = false;
    }
}

async function switchTask(taskKey) {
    state.activeTask = taskKey;
    const meta = state.metadata[taskKey];
    updateStatus("Loading ONNX model...");
    await ensureSession(taskKey);
    renderSummary(meta);
    renderInputs(taskKey, meta);
    renderMetrics(meta);
    document.getElementById("output").textContent = "";
    document.getElementById("probability-output").textContent = "";
    updateStatus(`Ready - ${meta.dataset} (${meta.bestModel}).`);
}

async function init() {
    try {
        const response = await fetch("metadata.json");
        state.metadata = await response.json();
        const selector = document.getElementById("task-select");
        selector.addEventListener("change", (event) =>
            switchTask(event.target.value)
        );
        await switchTask(selector.value);
        document
            .getElementById("predict-btn")
            .addEventListener("click", predict);
    } catch (error) {
        console.error("Initialization failed", error);
        updateStatus("Failed to load metadata.json", true);
    }
}

window.addEventListener("load", init);
