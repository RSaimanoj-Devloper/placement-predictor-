const API_BASE = "http://localhost:5000/api";

const FEATURES = [
  "cgpa",
  "internships",
  "projects",
  "certifications",
  "aptitude_score",
  "communication_skill",
  "backlogs",
];

const FEATURE_LABELS = {
  cgpa: "CGPA",
  internships: "Internships",
  projects: "Projects",
  certifications: "Certifications",
  aptitude_score: "Aptitude Score",
  communication_skill: "Communication",
  backlogs: "Backlogs",
};

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 100; // r=100

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const analyzeBtn = document.getElementById("analyzeBtn");
const gaugeFill = document.getElementById("gaugeFill");
const probabilityValue = document.getElementById("probabilityValue");
const verdictText = document.getElementById("verdictText");
const impactBars = document.getElementById("impactBars");
const modelAccuracy = document.getElementById("modelAccuracy");

// ---- Slider live readout sync ----
FEATURES.forEach((feature) => {
  const input = document.getElementById(feature);
  const output = document.getElementById(feature + "Val");
  input.addEventListener("input", () => {
    output.textContent = input.value;
  });
});

function readInputs() {
  const values = {};
  FEATURES.forEach((feature) => {
    values[feature] = parseFloat(document.getElementById(feature).value);
  });
  return values;
}

function setStatus(state, text) {
  statusDot.classList.remove("is-online", "is-offline");
  if (state === "online") statusDot.classList.add("is-online");
  if (state === "offline") statusDot.classList.add("is-offline");
  statusText.textContent = text;
}

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    setStatus("online", data.model_loaded ? "MODEL ONLINE" : "MODEL NOT LOADED");
    analyzeBtn.disabled = false;
  } catch (err) {
    setStatus("offline", "BACKEND OFFLINE — START FLASK SERVER");
    analyzeBtn.disabled = true;
  }
}

async function loadModelMetrics() {
  try {
    const res = await fetch(`${API_BASE}/metrics`);
    const data = await res.json();
    modelAccuracy.textContent = `ACC ${(data.accuracy * 100).toFixed(1)}%`;
  } catch (err) {
    modelAccuracy.textContent = "ACC --";
  }
}

function renderGauge(probability) {
  const offset = GAUGE_CIRCUMFERENCE - probability * GAUGE_CIRCUMFERENCE;
  gaugeFill.style.strokeDashoffset = offset;

  let color = "var(--magenta)";
  if (probability >= 0.5) color = "var(--cyan)";
  if (probability >= 0.75) color = "var(--violet)";
  gaugeFill.style.stroke = color;

  probabilityValue.textContent = `${Math.round(probability * 100)}%`;
}

function renderImpactBars(featureImportance, inputValues) {
  impactBars.innerHTML = "";
  const entries = Object.entries(featureImportance).sort((a, b) => b[1] - a[1]);
  const maxImportance = entries[0][1];

  entries.forEach(([feature, importance]) => {
    const pct = (importance / maxImportance) * 100;
    const wrapper = document.createElement("div");
    wrapper.className = "impact-bar";
    wrapper.innerHTML = `
      <div class="impact-bar__label">
        <span>${FEATURE_LABELS[feature] || feature}</span>
        <span>${inputValues[feature]}</span>
      </div>
      <div class="impact-bar__track">
        <div class="impact-bar__fill" style="width:0%"></div>
      </div>
    `;
    impactBars.appendChild(wrapper);
    requestAnimationFrame(() => {
      wrapper.querySelector(".impact-bar__fill").style.width = `${pct}%`;
    });
  });
}

async function runPrediction() {
  const values = readInputs();
  analyzeBtn.disabled = true;
  analyzeBtn.querySelector("span").textContent = "ANALYZING…";

  try {
    const [predictRes, importanceRes] = await Promise.all([
      fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
      }),
      fetch(`${API_BASE}/feature-importance`),
    ]);

    if (!predictRes.ok) {
      const errData = await predictRes.json();
      throw new Error((errData.errors || ["Prediction failed"]).join(", "));
    }

    const prediction = await predictRes.json();
    const featureImportance = await importanceRes.json();

    renderGauge(prediction.placed_probability);
    verdictText.textContent = prediction.verdict.toUpperCase();
    renderImpactBars(featureImportance, values);
  } catch (err) {
    verdictText.textContent = "ERROR — " + err.message;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.querySelector("span").textContent = "RUN PREDICTION";
  }
}

analyzeBtn.addEventListener("click", runPrediction);

checkHealth();
loadModelMetrics();
setInterval(checkHealth, 8000);
