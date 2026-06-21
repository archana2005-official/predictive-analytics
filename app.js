/* ==========================================
   Predictive Analytics Logic & Math Engine
   ========================================== */

// Application State
const state = {
  rawDataset: null,      // Raw uploaded or preset data array
  workingDataset: null,  // Preprocessed data array
  datasetType: 'regression', // 'regression' or 'timeseries'
  datasetName: '',
  columns: [],
  numericColumns: [],
  targetColumn: '',
  featureColumns: [],
  model: null,           // Trained model parameters
  charts: {
    fit: null,
    residuals: null
  }
};

// Initialize Application when DOM is ready
document.addEventListener("DOMContentLoaded", () => {
  setupEventListeners();
  loadPresetDataset('marketing'); // Load default dataset
});

// Event Listeners setup
function setupEventListeners() {
  // Preset Dataset Selector
  document.getElementById("preset-selector").addEventListener("change", (e) => {
    if (e.target.value) {
      loadPresetDataset(e.target.value);
    }
  });

  // Custom File Import
  const fileInput = document.getElementById("csv-file-input");
  const dropzone = document.getElementById("file-dropzone");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      handleCustomCSV(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleCustomCSV(e.target.files[0]);
    }
  });

  // Target Variable Change
  document.getElementById("target-select").addEventListener("change", (e) => {
    state.targetColumn = e.target.value;
    updateFeatureSelectionUI();
  });

  // Data Preprocessing Buttons
  document.getElementById("btn-clean-missing").addEventListener("click", cleanMissingValues);
  document.getElementById("btn-remove-outliers").addEventListener("click", cleanOutliers);
  document.getElementById("btn-normalize").addEventListener("click", normalizeData);
  document.getElementById("btn-reset-data").addEventListener("click", resetWorkingData);

  // Model Training Trigger
  document.getElementById("btn-train-model").addEventListener("click", triggerModelTraining);

  // Interactive Predictor Inputs
  document.getElementById("predictor-inputs").addEventListener("input", runInteractivePrediction);
  
  // Forecast horizon slider (Time Series)
  document.getElementById("forecast-horizon")?.addEventListener("input", (e) => {
    document.getElementById("horizon-val").textContent = e.target.value;
    if (state.model) {
      runTimeSeriesForecast();
    }
  });
}

/* ==========================================
   Data Ingestion & Presets
   ========================================== */

function loadPresetDataset(key) {
  const preset = PRESET_DATASETS[key];
  if (!preset) return;

  state.datasetName = preset.name;
  state.datasetType = preset.type;
  state.rawDataset = JSON.parse(JSON.stringify(preset.data)); // Deep copy
  
  document.getElementById("active-dataset-badge").textContent = preset.name;
  document.getElementById("active-type-badge").textContent = preset.type === 'regression' ? 'Regression' : 'Time Series';
  
  resetWorkingData();
}

function handleCustomCSV(file) {
  if (!file) return;

  // Visual status
  const dropzoneText = document.querySelector("#file-dropzone span");
  const oldText = dropzoneText.textContent;
  dropzoneText.textContent = "Parsing " + file.name + "...";

  Papa.parse(file, {
    header: true,
    dynamicTyping: true,
    skipEmptyLines: true,
    complete: function(results) {
      if (results.errors.length > 0) {
        alert("Error parsing CSV. Please ensure it's a valid CSV format.");
        dropzoneText.textContent = oldText;
        return;
      }
      
      state.datasetName = file.name.replace(/\.[^/.]+$/, "");
      state.rawDataset = results.data;
      
      // Determine if TimeSeries or Regression based on columns
      const cols = Object.keys(results.data[0]);
      const hasDateColumn = cols.some(col => {
        const val = results.data[0][col];
        return typeof val === 'string' && (val.includes('-') || val.includes('/') || isNaN(Date.parse(val)) === false);
      });

      state.datasetType = hasDateColumn ? 'timeseries' : 'regression';
      
      document.getElementById("active-dataset-badge").textContent = state.datasetName;
      document.getElementById("active-type-badge").textContent = state.datasetType === 'regression' ? 'Regression' : 'Time Series';
      
      // Clear preset selector selection
      document.getElementById("preset-selector").value = "";
      
      resetWorkingData();
      dropzoneText.textContent = "Import Complete!";
      setTimeout(() => { dropzoneText.textContent = "Drag & Drop CSV or Click to Upload"; }, 3000);
    }
  });
}

function resetWorkingData() {
  state.workingDataset = JSON.parse(JSON.stringify(state.rawDataset));
  state.model = null;
  
  // Hide predictor result card
  document.getElementById("predictor-result-card").style.display = "none";
  
  analyzeColumns();
  updateUIForDataset();
}

// Analyze column types and suggest targets/features
function analyzeColumns() {
  if (!state.workingDataset || state.workingDataset.length === 0) return;

  const sample = state.workingDataset[0];
  state.columns = Object.keys(sample);
  
  // Determine numeric columns
  state.numericColumns = state.columns.filter(col => {
    return state.workingDataset.every(row => {
      const val = row[col];
      return val === null || val === undefined || typeof val === 'number';
    });
  });

  if (state.datasetType === 'regression') {
    // Regression defaults: Last numeric column is Target, others are Features
    if (state.numericColumns.length > 0) {
      state.targetColumn = state.numericColumns[state.numericColumns.length - 1];
      state.featureColumns = state.numericColumns.filter(col => col !== state.targetColumn);
    } else {
      state.targetColumn = state.columns[state.columns.length - 1];
      state.featureColumns = state.columns.filter(col => col !== state.targetColumn);
    }
  } else {
    // Time Series defaults: First column (date/time index) is Feature, Second is Target
    state.featureColumns = [state.columns[0]];
    state.targetColumn = state.columns[1] || state.columns[0];
  }
}

/* ==========================================
   Data Processing & Cleaning
   ========================================== */

// Mean imputation for missing values
function cleanMissingValues() {
  if (!state.workingDataset) return;

  let imputedCount = 0;
  
  state.numericColumns.forEach(col => {
    // Calculate mean of non-nulls
    const validValues = state.workingDataset
      .map(row => row[col])
      .filter(val => val !== null && val !== undefined && !isNaN(val));
    
    if (validValues.length === 0) return;
    const mean = validValues.reduce((sum, val) => sum + val, 0) / validValues.length;

    state.workingDataset.forEach(row => {
      if (row[col] === null || row[col] === undefined || isNaN(row[col])) {
        row[col] = mean;
        imputedCount++;
      }
    });
  });

  showToast(`Cleaned missing values. Imputed ${imputedCount} cells with column means.`, 'success');
  updateUIForDataset();
}

// Outlier detection using IQR (Interquartile Range)
function cleanOutliers() {
  if (!state.workingDataset || state.workingDataset.length < 5) return;

  let initialLength = state.workingDataset.length;
  
  // Apply IQR outlier removal to numeric columns
  state.numericColumns.forEach(col => {
    const values = state.workingDataset
      .map(row => row[col])
      .filter(val => val !== null && val !== undefined && !isNaN(val))
      .sort((a, b) => a - b);

    if (values.length < 4) return;

    const q1Idx = Math.floor(values.length * 0.25);
    const q3Idx = Math.floor(values.length * 0.75);
    const q1 = values[q1Idx];
    const q3 = values[q3Idx];
    const iqr = q3 - q1;
    const lowerBound = q1 - 1.5 * iqr;
    const upperBound = q3 + 1.5 * iqr;

    state.workingDataset = state.workingDataset.filter(row => {
      const val = row[col];
      if (val === null || val === undefined || isNaN(val)) return true; // keep missing for imputation
      return val >= lowerBound && val <= upperBound;
    });
  });

  const removedCount = initialLength - state.workingDataset.length;
  showToast(`Outlier removal complete. Removed ${removedCount} rows.`, 'success');
  updateUIForDataset();
}

// Standardize/Normalize numerical fields to [0, 1]
function normalizeData() {
  if (!state.workingDataset || state.workingDataset.length === 0) return;

  state.numericColumns.forEach(col => {
    const values = state.workingDataset.map(row => row[col]).filter(v => v !== null && v !== undefined);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min;

    if (range === 0) return;

    state.workingDataset.forEach(row => {
      if (row[col] !== null && row[col] !== undefined) {
        row[col] = (row[col] - min) / range;
      }
    });
  });

  showToast("Dataset normalized scale configured [0 to 1].", "success");
  updateUIForDataset();
}

/* ==========================================
   UI Updating Methods
   ========================================== */

function updateUIForDataset() {
  // Update UI Panels
  populateDropdowns();
  renderSummaryStats();
  renderCorrelationMatrix();
  renderDatasetTable();
  updateConfigPanel();
  
  // Re-draw initial raw data charts (without predictions)
  renderCharts();
}

function populateDropdowns() {
  const targetSelect = document.getElementById("target-select");
  targetSelect.innerHTML = "";
  
  state.columns.forEach(col => {
    const opt = document.createElement("option");
    opt.value = col;
    opt.textContent = col;
    if (col === state.targetColumn) opt.selected = true;
    targetSelect.appendChild(opt);
  });

  updateFeatureSelectionUI();
}

function updateFeatureSelectionUI() {
  const featureList = document.getElementById("feature-checkboxes");
  featureList.innerHTML = "";

  if (state.datasetType === 'timeseries') {
    // In timeseries we select date and target
    const lbl = document.createElement("div");
    lbl.style.fontSize = "0.85rem";
    lbl.style.color = "var(--text-muted)";
    lbl.textContent = `Time Index column: ${state.featureColumns[0]}`;
    featureList.appendChild(lbl);
    return;
  }

  // Regression feature checkboxes
  state.columns.forEach(col => {
    if (col === state.targetColumn) return;

    const div = document.createElement("div");
    div.className = "switch-group";
    div.style.padding = "6px 10px";
    div.style.marginBottom = "6px";

    const label = document.createElement("span");
    label.className = "switch-label";
    label.textContent = col;

    const toggle = document.createElement("label");
    toggle.className = "switch";

    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = col;
    input.checked = state.featureColumns.includes(col);
    input.addEventListener("change", (e) => {
      if (e.target.checked) {
        if (!state.featureColumns.includes(col)) state.featureColumns.push(col);
      } else {
        state.featureColumns = state.featureColumns.filter(c => c !== col);
      }
    });

    const slider = document.createElement("span");
    slider.className = "slider-switch";

    toggle.appendChild(input);
    toggle.appendChild(slider);
    div.appendChild(label);
    div.appendChild(toggle);
    featureList.appendChild(div);
  });
}

function updateConfigPanel() {
  const regConfig = document.getElementById("regression-config");
  const tsConfig = document.getElementById("timeseries-config");
  
  if (state.datasetType === 'regression') {
    regConfig.style.display = "block";
    tsConfig.style.display = "none";
  } else {
    regConfig.style.display = "none";
    tsConfig.style.display = "block";
  }
}

function renderSummaryStats() {
  const container = document.getElementById("summary-stats-grid");
  container.innerHTML = "";

  if (!state.workingDataset || state.workingDataset.length === 0) return;

  state.numericColumns.forEach(col => {
    const values = state.workingDataset
      .map(row => row[col])
      .filter(v => v !== null && v !== undefined && !isNaN(v));

    if (values.length === 0) return;

    const mean = values.reduce((s, v) => s + v, 0) / values.length;
    const min = Math.min(...values);
    const max = Math.max(...values);
    
    // Std dev
    const variance = values.reduce((s, v) => s + Math.pow(v - mean, 2), 0) / values.length;
    const stdDev = Math.sqrt(variance);

    const missingCount = state.workingDataset.length - values.length;

    const card = document.createElement("div");
    card.className = "glass-card";
    card.innerHTML = `
      <div style="font-weight: 600; font-size: 0.95rem; margin-bottom: 8px; color: var(--color-primary);">${col}</div>
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.8rem; color: var(--text-muted);">
        <div>Mean: <strong style="color: var(--text-main);">${mean.toFixed(2)}</strong></div>
        <div>StdDev: <strong style="color: var(--text-main);">${stdDev.toFixed(2)}</strong></div>
        <div>Range: <strong style="color: var(--text-main);">${min.toFixed(1)}-${max.toFixed(1)}</strong></div>
        <div>Missing: <strong style="color: ${missingCount > 0 ? 'var(--color-danger)' : 'var(--text-main)'};">${missingCount}</strong></div>
      </div>
    `;
    container.appendChild(card);
  });
}

function renderCorrelationMatrix() {
  const container = document.getElementById("correlation-matrix-container");
  container.innerHTML = "";

  if (state.datasetType === 'timeseries' || state.numericColumns.length < 2) {
    container.innerHTML = `<p style="font-size: 0.85rem; color: var(--text-dim); text-align: center; padding: 20px;">Correlation matrix is relevant for multiple regression features.</p>`;
    return;
  }

  const numCols = state.numericColumns;
  const n = numCols.length;
  
  // Build Pearson Correlation Coefficients
  const correlations = [];
  for (let i = 0; i < n; i++) {
    correlations[i] = [];
    for (let j = 0; j < n; j++) {
      correlations[i][j] = calculatePearsonCorrelation(numCols[i], numCols[j]);
    }
  }

  // Render Grid
  const table = document.createElement("table");
  table.style.tableLayout = "fixed";
  
  // Header
  const headerTr = document.createElement("tr");
  headerTr.appendChild(document.createElement("th")); // top-left empty
  numCols.forEach(col => {
    const th = document.createElement("th");
    th.textContent = col;
    th.style.fontSize = "0.75rem";
    headerTr.appendChild(th);
  });
  table.appendChild(headerTr);

  // Rows
  for (let i = 0; i < n; i++) {
    const tr = document.createElement("tr");
    const rowHeader = document.createElement("td");
    rowHeader.textContent = numCols[i];
    rowHeader.style.fontWeight = "600";
    rowHeader.style.fontSize = "0.75rem";
    tr.appendChild(rowHeader);

    for (let j = 0; j < n; j++) {
      const td = document.createElement("td");
      const rVal = correlations[i][j];
      td.textContent = rVal.toFixed(2);
      td.style.textAlign = "center";
      td.style.fontSize = "0.8rem";

      // Color mapping: Positive corellation = blue, negative = red
      if (rVal >= 0) {
        td.style.backgroundColor = `rgba(59, 130, 246, ${rVal * 0.6})`;
      } else {
        td.style.backgroundColor = `rgba(239, 68, 68, ${Math.abs(rVal) * 0.6})`;
      }
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }
  container.appendChild(table);
}

function calculatePearsonCorrelation(colA, colB) {
  const rows = state.workingDataset.filter(row => {
    return row[colA] !== null && row[colA] !== undefined &&
           row[colB] !== null && row[colB] !== undefined;
  });

  if (rows.length === 0) return 0;

  const valsA = rows.map(r => r[colA]);
  const valsB = rows.map(r => r[colB]);

  const meanA = valsA.reduce((sum, v) => sum + v, 0) / valsA.length;
  const meanB = valsB.reduce((sum, v) => sum + v, 0) / valsB.length;

  let num = 0;
  let denA = 0;
  let denB = 0;

  for (let i = 0; i < rows.length; i++) {
    const diffA = valsA[i] - meanA;
    const diffB = valsB[i] - meanB;
    num += diffA * diffB;
    denA += diffA * diffA;
    denB += diffB * diffB;
  }

  if (denA === 0 || denB === 0) return 0;
  return num / Math.sqrt(denA * denB);
}

function renderDatasetTable() {
  const thead = document.getElementById("table-head");
  const tbody = document.getElementById("table-body");
  thead.innerHTML = "";
  tbody.innerHTML = "";

  if (!state.workingDataset || state.workingDataset.length === 0) return;

  // Header row
  const headerTr = document.createElement("tr");
  state.columns.forEach(col => {
    const th = document.createElement("th");
    th.textContent = col;
    headerTr.appendChild(th);
  });
  thead.appendChild(headerTr);

  // Data rows (preview first 20 rows)
  const previewRows = state.workingDataset.slice(0, 20);
  previewRows.forEach(row => {
    const tr = document.createElement("tr");
    state.columns.forEach(col => {
      const td = document.createElement("td");
      const val = row[col];
      td.textContent = (typeof val === 'number') ? val.toFixed(2) : val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  const rowCounter = document.getElementById("table-row-counter");
  if (rowCounter) {
    rowCounter.textContent = `Showing top 20 of ${state.workingDataset.length} rows`;
  }
}

/* ==========================================
   Model Building & Training Engines
   ========================================== */

function triggerModelTraining() {
  const trainProgress = document.getElementById("train-progress-container");
  const progressFill = document.getElementById("train-progress-fill");
  const progressText = document.getElementById("train-progress-text");
  const btnTrain = document.getElementById("btn-train-model");

  btnTrain.disabled = true;
  trainProgress.style.display = "flex";
  progressFill.style.width = "0%";
  progressText.textContent = "Analyzing structure...";

  let pct = 0;
  const interval = setInterval(() => {
    pct += 10;
    progressFill.style.width = pct + "%";
    
    if (pct === 30) {
      progressText.textContent = "Pre-processing matrices...";
    } else if (pct === 60) {
      progressText.textContent = "Fitting coefficients via gradient minimization...";
    } else if (pct === 90) {
      progressText.textContent = "Evaluating residual errors...";
    } else if (pct >= 100) {
      clearInterval(interval);
      setTimeout(() => {
        executeModelFitting();
        trainProgress.style.display = "none";
        btnTrain.disabled = false;
        showToast("Model trained successfully!", "success");
      }, 300);
    }
  }, 80);
}

function executeModelFitting() {
  if (state.datasetType === 'regression') {
    trainRegressionModel();
  } else {
    trainTimeSeriesModel();
  }
}

// MULTIPLE LINEAR REGRESSION / POLYNOMIAL REGRESSION
function trainRegressionModel() {
  const degree = parseInt(document.getElementById("poly-degree").value) || 1;
  const target = state.targetColumn;
  const features = state.featureColumns;

  if (features.length === 0) {
    alert("Please select at least one feature column for regression.");
    return;
  }

  // Build X and Y matrices
  // For Polynomial Regression of degree d, if single feature x, X has columns: [1, x, x^2, ..., x^d]
  // If multiple features and degree > 1, we still construct polynomial features.
  // For multiple features, we'll implement simple linear regression or polynomial mappings.
  // Let's implement full polynomial feature mapping.
  
  const N = state.workingDataset.length;
  const Y = [];
  const X = [];

  for (let i = 0; i < N; i++) {
    const row = state.workingDataset[i];
    Y.push(row[target]);

    const xRow = [1]; // Bias term
    
    features.forEach(feat => {
      const val = row[feat];
      for (let d = 1; d <= degree; d++) {
        xRow.push(Math.pow(val, d));
      }
    });
    X.push(xRow);
  }

  // Solve Normal Equation: (X^T * X) * Beta = X^T * Y
  // 1. Compute X^T (transpose)
  const XT = transposeMatrix(X);
  
  // 2. Compute XT_X = X^T * X
  const XT_X = multiplyMatrices(XT, X);

  // Add Ridge Regularization (L2) to ensure matrix invertibility
  const lambda = 1e-5;
  for (let i = 0; i < XT_X.length; i++) {
    XT_X[i][i] += lambda;
  }

  // 3. Compute XT_Y = X^T * Y
  const XT_Y = multiplyMatrixVector(XT, Y);

  // 4. Solve System of Linear Equations via Gaussian Elimination
  try {
    const Beta = solveLinearSystem(XT_X, XT_Y);
    
    // Save trained model parameters
    state.model = {
      type: "regression",
      degree: degree,
      features: features,
      target: target,
      coefficients: Beta.slice(1),
      intercept: Beta[0]
    };

    calculateRegressionMetrics(X, Y);
    setupPredictorPlayground();
    renderCharts();
  } catch (err) {
    console.error(err);
    alert("Error fitting model. The features might be highly collinear. Try reducing feature counts.");
  }
}

// TIME SERIES FORECASTING: Simple & Holt's Exponential Smoothing
function trainTimeSeriesModel() {
  const modelStyle = document.getElementById("timeseries-type").value; // 'ses' or 'holt'
  const alpha = parseFloat(document.getElementById("ts-alpha").value) || 0.3;
  const beta = parseFloat(document.getElementById("ts-beta").value) || 0.1;

  const target = state.targetColumn;
  const timeCol = state.featureColumns[0];

  const N = state.workingDataset.length;
  const Y = state.workingDataset.map(row => row[target]);
  const dates = state.workingDataset.map(row => row[timeCol]);

  let level = new Array(N).fill(0);
  let trend = new Array(N).fill(0);
  let fitted = new Array(N).fill(0);

  if (modelStyle === 'ses') {
    // Simple Exponential Smoothing
    level[0] = Y[0];
    fitted[0] = Y[0];

    for (let t = 1; t < N; t++) {
      level[t] = alpha * Y[t] + (1 - alpha) * level[t-1];
      fitted[t] = level[t-1]; // Fitted/One-step forecast
    }
    
    state.model = {
      type: "timeseries",
      subtype: "ses",
      alpha: alpha,
      target: target,
      timeCol: timeCol,
      level: level[N-1],
      trend: 0,
      fitted: fitted
    };
  } else {
    // Holt's Linear Trend (Double Exponential Smoothing)
    level[0] = Y[0];
    trend[0] = Y[1] - Y[0];
    fitted[0] = Y[0];

    for (let t = 1; t < N; t++) {
      level[t] = alpha * Y[t] + (1 - alpha) * (level[t-1] + trend[t-1]);
      trend[t] = beta * (level[t] - level[t-1]) + (1 - beta) * trend[t-1];
      fitted[t] = level[t-1] + trend[t-1];
    }

    state.model = {
      type: "timeseries",
      subtype: "holt",
      alpha: alpha,
      beta: beta,
      target: target,
      timeCol: timeCol,
      level: level[N-1],
      trend: trend[N-1],
      fitted: fitted
    };
  }

  calculateTimeSeriesMetrics(Y, fitted);
  setupTimeSeriesPlayground();
  renderCharts();
}

/* ==========================================
   Matrix Algebra Helper Functions
   ========================================== */

function transposeMatrix(A) {
  const rows = A.length;
  const cols = A[0].length;
  const AT = [];
  for (let c = 0; c < cols; c++) {
    AT[c] = [];
    for (let r = 0; r < rows; r++) {
      AT[c][r] = A[r][c];
    }
  }
  return AT;
}

function multiplyMatrices(A, B) {
  const rowsA = A.length;
  const colsA = A[0].length;
  const colsB = B[0].length;
  const C = [];

  for (let r = 0; r < rowsA; r++) {
    C[r] = [];
    for (let c = 0; c < colsB; c++) {
      let sum = 0;
      for (let k = 0; k < colsA; k++) {
        sum += A[r][k] * B[k][c];
      }
      C[r][c] = sum;
    }
  }
  return C;
}

function multiplyMatrixVector(A, V) {
  const rows = A.length;
  const cols = A[0].length;
  const res = [];
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      sum += A[r][c] * V[c];
    }
    res[r] = sum;
  }
  return res;
}

function solveLinearSystem(A, B) {
  const n = B.length;
  const M = A.map((row, i) => [...row, B[i]]);

  for (let i = 0; i < n; i++) {
    // Pivoting
    let maxEl = Math.abs(M[i][i]);
    let maxRow = i;
    for (let k = i + 1; k < n; k++) {
      if (Math.abs(M[k][i]) > maxEl) {
        maxEl = Math.abs(M[k][i]);
        maxRow = k;
      }
    }

    if (maxEl < 1e-12) {
      throw new Error("Matrix is singular or near-singular");
    }

    const temp = M[maxRow];
    M[maxRow] = M[i];
    M[i] = temp;

    // Row elimination
    for (let k = i + 1; k < n; k++) {
      const c = -M[k][i] / M[i][i];
      for (let j = i; j <= n; j++) {
        if (i === j) {
          M[k][j] = 0;
        } else {
          M[k][j] += c * M[i][j];
        }
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    x[i] = M[i][n] / M[i][i];
    for (let k = i - 1; k >= 0; k--) {
      M[k][n] -= M[k][i] * x[i];
    }
  }
  return x;
}

/* ==========================================
   Accuracy Evaluation Metrics
   ========================================== */

function calculateRegressionMetrics(X, Y) {
  const N = Y.length;
  const predictions = [];
  let sumY = 0;
  
  for (let i = 0; i < N; i++) {
    sumY += Y[i];
    // Calculate prediction: Intercept + Sum(Coef_j * X_j)
    let pred = state.model.intercept;
    let idx = 0;
    
    state.model.features.forEach(feat => {
      const val = state.workingDataset[i][feat];
      for (let d = 1; d <= state.model.degree; d++) {
        pred += state.model.coefficients[idx] * Math.pow(val, d);
        idx++;
      }
    });
    predictions.push(pred);
  }

  const meanY = sumY / N;
  let sse = 0; // sum of squared errors
  let sst = 0; // total sum of squares
  let maeSum = 0;

  for (let i = 0; i < N; i++) {
    const error = Y[i] - predictions[i];
    sse += error * error;
    sst += Math.pow(Y[i] - meanY, 2);
    maeSum += Math.abs(error);
  }

  const mse = sse / N;
  const rmse = Math.sqrt(mse);
  const mae = maeSum / N;
  const r2 = sst === 0 ? 0 : (1 - (sse / sst));

  // Store predictions in state for plotting
  state.model.predictions = predictions;
  state.model.residuals = Y.map((y, i) => y - predictions[i]);

  // Display metrics
  document.getElementById("metric-r2").textContent = r2.toFixed(4);
  document.getElementById("metric-rmse").textContent = rmse.toFixed(3);
  document.getElementById("metric-mae").textContent = mae.toFixed(3);
  document.getElementById("metric-mse").textContent = mse.toFixed(3);
}

function calculateTimeSeriesMetrics(Y, fitted) {
  const N = Y.length;
  let sse = 0;
  let maeSum = 0;
  let sumY = 0;

  for (let i = 0; i < N; i++) {
    sumY += Y[i];
    const error = Y[i] - fitted[i];
    sse += error * error;
    maeSum += Math.abs(error);
  }

  const meanY = sumY / N;
  let sst = 0;
  for (let i = 0; i < N; i++) {
    sst += Math.pow(Y[i] - meanY, 2);
  }

  const mse = sse / N;
  const rmse = Math.sqrt(mse);
  const mae = maeSum / N;
  const r2 = sst === 0 ? 0 : (1 - (sse / sst));

  state.model.residuals = Y.map((y, i) => y - fitted[i]);

  // Display metrics
  document.getElementById("metric-r2").textContent = r2.toFixed(4);
  document.getElementById("metric-rmse").textContent = rmse.toFixed(3);
  document.getElementById("metric-mae").textContent = mae.toFixed(3);
  document.getElementById("metric-mse").textContent = mse.toFixed(3);
}

/* ==========================================
   Prediction Playground / Sandbox UI
   ========================================== */

function setupPredictorPlayground() {
  const container = document.getElementById("predictor-inputs");
  container.innerHTML = "";

  document.getElementById("timeseries-playground-section").style.display = "none";
  document.getElementById("regression-playground-section").style.display = "block";
  document.getElementById("predictor-result-card").style.display = "flex";

  state.model.features.forEach(feat => {
    // Get range of training data to construct sliders
    const values = state.workingDataset.map(row => row[feat]);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const avg = values.reduce((s, v) => s + v, 0) / values.length;

    const div = document.createElement("div");
    div.className = "slider-container";
    div.innerHTML = `
      <div class="slider-info">
        <span class="input-label">${feat}</span>
        <span class="slider-val" id="val-${feat}">${avg.toFixed(1)}</span>
      </div>
      <input type="range" class="form-slider" id="slide-${feat}" min="${min}" max="${max}" step="${((max-min)/100).toFixed(2)}" value="${avg}">
    `;
    container.appendChild(div);

    // Sync label with slider
    const slider = div.querySelector('input');
    slider.addEventListener("input", (e) => {
      document.getElementById(`val-${feat}`).textContent = parseFloat(e.target.value).toFixed(1);
      runInteractivePrediction();
    });
  });

  runInteractivePrediction();
}

function runInteractivePrediction() {
  if (!state.model || state.model.type !== 'regression') return;

  let prediction = state.model.intercept;
  let idx = 0;

  state.model.features.forEach(feat => {
    const slider = document.getElementById(`slide-${feat}`);
    if (!slider) return;
    const val = parseFloat(slider.value);

    // Add polynomial terms: beta * x^d
    for (let d = 1; d <= state.model.degree; d++) {
      prediction += state.model.coefficients[idx] * Math.pow(val, d);
      idx++;
    }
  });

  document.getElementById("prediction-result-val").textContent = prediction.toFixed(2);
}

function setupTimeSeriesPlayground() {
  document.getElementById("regression-playground-section").style.display = "none";
  document.getElementById("timeseries-playground-section").style.display = "block";
  document.getElementById("predictor-result-card").style.display = "none"; // Result is shown on chart instead

  runTimeSeriesForecast();
}

function runTimeSeriesForecast() {
  if (!state.model || state.model.type !== 'timeseries') return;

  const horizon = parseInt(document.getElementById("forecast-horizon").value) || 12;
  const N = state.workingDataset.length;
  
  const target = state.model.target;
  const timeCol = state.model.timeCol;

  const lastRow = state.workingDataset[N-1];
  const lastTime = lastRow[timeCol];

  const forecasts = [];
  const timeLabels = [];

  const isNumericTime = typeof lastTime === 'number';

  for (let h = 1; h <= horizon; h++) {
    let forecastVal = 0;
    if (state.model.subtype === 'ses') {
      forecastVal = state.model.level;
    } else {
      forecastVal = state.model.level + h * state.model.trend;
    }
    forecasts.push(forecastVal);

    if (isNumericTime) {
      timeLabels.push(lastTime + h);
    } else {
      // Date formatting assumptions (Month/Year increments)
      const date = new Date(Date.parse(lastTime));
      if (!isNaN(date.getTime())) {
        date.setMonth(date.getMonth() + h);
        timeLabels.push(date.toISOString().slice(0, 7)); // YYYY-MM
      } else {
        timeLabels.push(`t+${h}`);
      }
    }
  }

  state.model.forecasts = forecasts;
  state.model.forecastLabels = timeLabels;

  // Re-draw chart with forecast projections
  renderCharts();
}

/* ==========================================
   Visualizations & Chart.js Engine
   ========================================== */

function renderCharts() {
  const ctxFit = document.getElementById("fit-chart").getContext("2d");
  const ctxResiduals = document.getElementById("residuals-chart").getContext("2d");

  // Destroy existing charts to prevent canvas ghosting
  if (state.charts.fit) state.charts.fit.destroy();
  if (state.charts.residuals) state.charts.residuals.destroy();

  const primaryCol = "#3b82f6";
  const accentCol = "#a855f7";
  const textCol = "#f3f4f6";
  const gridCol = "rgba(255, 255, 255, 0.05)";

  if (state.datasetType === 'regression') {
    // Regression fit visualization
    // If multiple features, show target vs. First selected feature.
    // If polynomial, show curve.
    
    const feat = state.featureColumns[0];
    const target = state.targetColumn;

    if (!feat) return;

    // Sort by feature value to render linear line/curve cleanly
    const scatterPoints = state.workingDataset.map((row, i) => ({
      x: row[feat],
      y: row[target],
      pred: state.model ? state.model.predictions[i] : null
    })).sort((a, b) => a.x - b.x);

    const actualData = scatterPoints.map(pt => ({ x: pt.x, y: pt.y }));
    const predictedData = scatterPoints.filter(pt => pt.pred !== null).map(pt => ({ x: pt.x, y: pt.pred }));

    const datasets = [
      {
        label: "Actual Values",
        data: actualData,
        backgroundColor: "rgba(59, 130, 246, 0.6)",
        borderColor: primaryCol,
        borderWidth: 1,
        type: 'scatter',
        pointRadius: 5,
        pointHoverRadius: 7
      }
    ];

    if (state.model) {
      datasets.push({
        label: "Regression Prediction Line",
        data: predictedData,
        borderColor: accentCol,
        backgroundColor: "transparent",
        borderWidth: 3,
        type: 'line',
        pointRadius: 0,
        showLine: true,
        fill: false,
        tension: 0.15
      });
    }

    state.charts.fit = new Chart(ctxFit, {
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            type: 'linear',
            position: 'bottom',
            grid: { color: gridCol },
            title: { display: true, text: feat, color: textCol },
            ticks: { color: textCol }
          },
          y: {
            grid: { color: gridCol },
            title: { display: true, text: target, color: textCol },
            ticks: { color: textCol }
          }
        },
        plugins: {
          legend: { labels: { color: textCol } }
        }
      }
    });

    // Residual Plot
    if (state.model && state.model.residuals) {
      const residualPoints = scatterPoints.map((pt, i) => ({
        x: pt.x,
        y: state.model.residuals[i]
      }));

      state.charts.residuals = new Chart(ctxResiduals, {
        type: 'scatter',
        data: {
          datasets: [{
            label: "Residuals (y - ŷ)",
            data: residualPoints,
            backgroundColor: "rgba(245, 158, 11, 0.6)",
            borderColor: "#f59e0b",
            pointRadius: 4
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: {
              type: 'linear',
              position: 'bottom',
              grid: { color: gridCol },
              ticks: { color: textCol }
            },
            y: {
              grid: { color: gridCol },
              ticks: { color: textCol }
            }
          },
          plugins: {
            legend: { labels: { color: textCol } }
          }
        }
      });
    }

  } else {
    // Time Series Forecast Chart
    const timeCol = state.featureColumns[0];
    const target = state.targetColumn;

    const labels = state.workingDataset.map(row => row[timeCol]);
    const actualVals = state.workingDataset.map(row => row[target]);

    const datasets = [
      {
        label: "Historical Values",
        data: actualVals,
        borderColor: primaryCol,
        backgroundColor: "rgba(59, 130, 246, 0.15)",
        fill: true,
        borderWidth: 2,
        tension: 0.2
      }
    ];

    if (state.model) {
      // One-step fitted points
      datasets.push({
        label: "Model Fitted (Historical)",
        data: state.model.fitted,
        borderColor: "rgba(168, 85, 247, 0.5)",
        borderDash: [5, 5],
        fill: false,
        borderWidth: 2,
        tension: 0.2
      });

      // Future Forecast projections
      if (state.model.forecasts) {
        // Construct extended label and forecast lines starting at last data point
        const allLabels = [...labels, ...state.model.forecastLabels];
        const forecastLine = new Array(labels.length - 1).fill(null);
        forecastLine.push(actualVals[actualVals.length - 1]); // Connect with historical
        forecastLine.push(...state.model.forecasts);

        datasets.push({
          label: "Future Forecast",
          data: forecastLine,
          borderColor: "#10b981",
          backgroundColor: "rgba(16, 185, 129, 0.1)",
          fill: true,
          borderWidth: 3,
          tension: 0.2
        });

        // Re-scale labels
        state.charts.fit = new Chart(ctxFit, {
          type: 'line',
          data: {
            labels: allLabels,
            datasets: datasets
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              x: { grid: { color: gridCol }, ticks: { color: textCol } },
              y: { grid: { color: gridCol }, ticks: { color: textCol } }
            },
            plugins: {
              legend: { labels: { color: textCol } }
            }
          }
        });
      }
    } else {
      state.charts.fit = new Chart(ctxFit, {
        type: 'line',
        data: {
          labels: labels,
          datasets: datasets
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { grid: { color: gridCol }, ticks: { color: textCol } },
            y: { grid: { color: gridCol }, ticks: { color: textCol } }
          },
          plugins: {
            legend: { labels: { color: textCol } }
          }
        }
      });
    }

    // Residual plot for Time Series
    if (state.model && state.model.residuals) {
      state.charts.residuals = new Chart(ctxResiduals, {
        type: 'bar',
        data: {
          labels: labels,
          datasets: [{
            label: "Residuals (y - ŷ)",
            data: state.model.residuals,
            backgroundColor: "rgba(239, 68, 68, 0.5)",
            borderColor: "rgba(239, 68, 68, 0.8)",
            borderWidth: 1
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { grid: { color: gridCol }, ticks: { color: textCol } },
            y: { grid: { color: gridCol }, ticks: { color: textCol } }
          },
          plugins: {
            legend: { labels: { color: textCol } }
          }
        }
      });
    }
  }
}

// Visual Toast System for user feedback
function showToast(message, type = 'success') {
  const container = document.createElement("div");
  container.style.position = "fixed";
  container.style.bottom = "20px";
  container.style.right = "20px";
  container.style.background = type === 'success' ? 'var(--color-success)' : 'var(--color-danger)';
  container.style.color = "white";
  container.style.padding = "12px 24px";
  container.style.borderRadius = "var(--border-radius-md)";
  container.style.zIndex = "1000";
  container.style.boxShadow = "0 4px 12px rgba(0,0,0,0.15)";
  container.style.fontFamily = "var(--font-heading)";
  container.style.fontWeight = "600";
  container.style.fontSize = "0.9rem";
  container.style.opacity = "0";
  container.style.transform = "translateY(20px)";
  container.style.transition = "all 0.3s ease";
  
  document.body.appendChild(container);
  container.textContent = message;
  
  // Trigger animation
  setTimeout(() => {
    container.style.opacity = "1";
    container.style.transform = "translateY(0)";
  }, 10);

  // Fade out
  setTimeout(() => {
    container.style.opacity = "0";
    container.style.transform = "translateY(20px)";
    setTimeout(() => container.remove(), 300);
  }, 3000);
}
