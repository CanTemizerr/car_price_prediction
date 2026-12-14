const I18N = {
  tr: {
    app_title: "CarPrice Değerleme Paneli",
    app_subtitle: "Makine Öğrenmesi Tabanlı İkinci El Araç Fiyat Tahmini",
    form_heading: "Araç Özellikleri",
    presets_label: "Hızlı Örnekler:",
    lbl_brand: "Marka",
    lbl_model: "Model",
    lbl_year: "Model Yılı",
    lbl_mileage: "Kilometre / Mil",
    lbl_fuel: "Yakıt Tipi",
    lbl_tx: "Şanzıman",
    lbl_hp: "Motor Gücü (HP)",
    lbl_engine_size: "Motor Hacmi (L)",
    lbl_cylinders: "Silindir Sayısı",
    lbl_color: "Dış Renk",
    lbl_accident: "Hasar / Kaza Kaydı",
    acc_none: "Kaza Kaydı Yok",
    acc_reported: "En Az 1 Kaza / Hasar Kayıtlı",
    acc_unknown: "Bilinmiyor",
    lbl_title: "Temiz Ruhsat (Clean Title)",
    title_yes: "Evet (Clean Title)",
    title_unknown: "Belirtilmemiş",
    title_no: "Hayır",
    lbl_turbo: "Turbo / Supercharger Beslemeli Motor",
    btn_predict: "Fiyatı Tahmin Et",
    result_heading: "Tahmini Piyasa Değeri",
    lbl_range: "Beklenen Piyasa Aralığı (%80):",
    stat_age: "Araç Yaşı",
    stat_annual: "Yıllık Ort. Mil",
    stat_usage: "Kullanım Yoğunluğu",
    tab_models: "Model Karşılaştırması",
    tab_features: "Önemli Değişkenler",
    th_model: "Model",
    dataset_badge: (rows, brands) => `${rows.toLocaleString("tr-TR")} araç • ${brands} marka`,
    baseline_text: (r2, mae) => `İlk Notebook (XGBoost) referansı: Test R² = ${r2} | MAE = $${Math.round(mae).toLocaleString("en-US")}`,
    usage_map: { Low: "Düşük", Normal: "Normal", High: "Yüksek" },
    years_suffix: " yıl",
  },
  en: {
    app_title: "CarPrice Valuation Studio",
    app_subtitle: "Machine Learning Used Car Price Prediction Dashboard",
    form_heading: "Vehicle Specifications",
    presets_label: "Quick Presets:",
    lbl_brand: "Brand",
    lbl_model: "Model",
    lbl_year: "Model Year",
    lbl_mileage: "Odometer",
    lbl_fuel: "Fuel Type",
    lbl_tx: "Transmission",
    lbl_hp: "Horsepower (HP)",
    lbl_engine_size: "Engine Size (L)",
    lbl_cylinders: "Cylinders",
    lbl_color: "Exterior Color",
    lbl_accident: "Accident History",
    acc_none: "None Reported",
    acc_reported: "At Least 1 Accident Reported",
    acc_unknown: "Unknown",
    lbl_title: "Clean Title",
    title_yes: "Yes (Clean Title)",
    title_unknown: "Not Specified",
    title_no: "No",
    lbl_turbo: "Turbocharged / Supercharged Engine",
    btn_predict: "Estimate Market Price",
    result_heading: "Estimated Market Value",
    lbl_range: "Expected Market Range (80%):",
    stat_age: "Vehicle Age",
    stat_annual: "Avg. Miles / Yr",
    stat_usage: "Usage Intensity",
    tab_models: "Model Benchmarks",
    tab_features: "Feature Importance",
    th_model: "Model",
    dataset_badge: (rows, brands) => `${rows.toLocaleString("en-US")} cars • ${brands} brands`,
    baseline_text: (r2, mae) => `Initial Notebook baseline: Test R² = ${r2} | MAE = $${Math.round(mae).toLocaleString("en-US")}`,
    usage_map: { Low: "Low", Normal: "Normal", High: "High" },
    years_suffix: " yrs",
  },
};

let currentLang = "tr";
let distanceUnit = "mi";
let appMetadata = null;
let lastPrediction = null;

const fmtUSD = (num) =>
  "$" + Math.round(num).toLocaleString("en-US");

function applyTranslations() {
  const dict = I18N[currentLang];
  document.documentElement.lang = currentLang;
  document.getElementById("langToggle").textContent = currentLang === "tr" ? "EN" : "TR";

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (typeof dict[key] === "string") {
      el.textContent = dict[key];
    }
  });

  if (appMetadata) {
    const ds = appMetadata.dataset;
    document.getElementById("datasetBadge").textContent = dict.dataset_badge(ds.trained_rows, ds.brand_count);
    const base = appMetadata.notebook_baseline;
    if (base) {
      document.getElementById("baselineNote").textContent = dict.baseline_text(base.r2, base.mae);
    }
  }
  if (lastPrediction) {
    renderPrediction(lastPrediction);
  }
}

function populateSelect(el, items, selectedVal) {
  el.innerHTML = "";
  items.forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    if (item === selectedVal) opt.selected = true;
    el.appendChild(opt);
  });
}

function syncModelsForBrand(brand, autoSelectFirst = true) {
  const models = (appMetadata?.catalog?.brands?.[brand]) || [];
  const datalist = document.getElementById("modelList");
  datalist.innerHTML = "";
  models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.model;
    datalist.appendChild(opt);
  });
  if (autoSelectFirst && models.length > 0) {
    document.getElementById("modelInput").value = models[0].model;
    applyModelDefaults(brand, models[0].model);
  }
}

function applyModelDefaults(brand, modelName) {
  const models = (appMetadata?.catalog?.brands?.[brand]) || [];
  const match = models.find((m) => m.model.toLowerCase() === modelName.trim().toLowerCase());
  if (!match) return;
  document.getElementById("hpInput").value = match.hp;
  document.getElementById("engineSizeInput").value = match.engine_size;
  document.getElementById("cylindersInput").value = match.cylinders;
  document.getElementById("turboCheck").checked = Boolean(match.is_turbo);
  if (match.fuel_type) document.getElementById("fuelSelect").value = match.fuel_type;
  if (match.transmission) document.getElementById("txSelect").value = match.transmission;
}

function loadPreset(preset) {
  document.getElementById("brandSelect").value = preset.brand;
  syncModelsForBrand(preset.brand, false);
  document.getElementById("modelInput").value = preset.model;
  document.getElementById("yearInput").value = preset.model_year;
  const distVal = distanceUnit === "km" ? Math.round(preset.milage * 1.60934) : preset.milage;
  document.getElementById("milageInput").value = distVal;
  document.getElementById("fuelSelect").value = preset.fuel_type;
  document.getElementById("txSelect").value = preset.transmission;
  document.getElementById("hpInput").value = preset.horsepower;
  document.getElementById("engineSizeInput").value = preset.engine_size;
  document.getElementById("cylindersInput").value = preset.cylinders;
  document.getElementById("turboCheck").checked = preset.is_turbo;
  document.getElementById("accidentSelect").value = preset.accident;
  document.getElementById("titleSelect").value = preset.clean_title;
  document.getElementById("colorSelect").value = preset.ext_col;
  submitPrediction();
}

function renderBenchmarks(benchmarks, bestName) {
  const tbody = document.getElementById("benchmarkBody");
  tbody.innerHTML = "";
  benchmarks.forEach((b) => {
    const tr = document.createElement("tr");
    if (b.model === bestName) tr.className = "best-row";
    tr.innerHTML = `
      <td>${b.model}</td>
      <td>${b.r2.toFixed(4)}</td>
      <td>${b.cv_r2_mean.toFixed(4)}</td>
      <td>${fmtUSD(b.mae)}</td>
      <td>${fmtUSD(b.rmse)}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderFeatureImportances(items) {
  const wrap = document.getElementById("importanceList");
  wrap.innerHTML = "";
  const maxVal = Math.max(...items.map((i) => i.importance), 0.01);
  items.forEach((item) => {
    const cleanName = item.feature
      .replace(/^(num|low_cat|high_cat)__/, "")
      .replace("brand_model", "brand + model");
    const widthPct = Math.min(100, (item.importance / maxVal) * 100);
    const row = document.createElement("div");
    row.className = "imp-row";
    row.innerHTML = `
      <span class="imp-name" title="${cleanName}">${cleanName}</span>
      <div class="imp-track"><div class="imp-fill" style="width:${widthPct.toFixed(1)}%"></div></div>
      <span class="imp-val">${(item.importance * 100).toFixed(1)}%</span>
    `;
    wrap.appendChild(row);
  });
}

function renderPrediction(data) {
  lastPrediction = data;
  const dict = I18N[currentLang];
  document.getElementById("predictedPrice").textContent = fmtUSD(data.predicted_price);
  document.getElementById("priceRange").textContent = `${fmtUSD(data.price_low)} – ${fmtUSD(data.price_high)}`;
  document.getElementById("activeModelTag").textContent = data.model_used;
  document.getElementById("statAge").textContent = `${data.insights.vehicle_age}${dict.years_suffix}`;
  document.getElementById("statMpy").textContent = Number(data.insights.miles_per_year).toLocaleString("en-US");
  const rawUsage = data.insights.usage_level;
  document.getElementById("statUsage").textContent = dict.usage_map[rawUsage] || rawUsage;
}

async function submitPrediction(event) {
  if (event) event.preventDefault();
  const errBox = document.getElementById("errorBox");
  errBox.hidden = true;

  const rawDist = Number(document.getElementById("milageInput").value) || 0;
  const miles = distanceUnit === "km" ? rawDist / 1.60934 : rawDist;

  const payload = {
    brand: document.getElementById("brandSelect").value,
    model: document.getElementById("modelInput").value.trim() || "Unknown",
    model_year: Number(document.getElementById("yearInput").value),
    milage: Math.round(miles),
    fuel_type: document.getElementById("fuelSelect").value,
    transmission: document.getElementById("txSelect").value,
    horsepower: Number(document.getElementById("hpInput").value) || null,
    engine_size: document.getElementById("engineSizeInput").value !== "" ? Number(document.getElementById("engineSizeInput").value) : null,
    cylinders: document.getElementById("cylindersInput").value !== "" ? Number(document.getElementById("cylindersInput").value) : null,
    is_turbo: document.getElementById("turboCheck").checked,
    accident: document.getElementById("accidentSelect").value,
    clean_title: document.getElementById("titleSelect").value,
    ext_col: document.getElementById("colorSelect").value,
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    renderPrediction(data);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.hidden = false;
  }
}

async function initPanel() {
  const res = await fetch("/api/metadata");
  appMetadata = await res.json();
  const cat = appMetadata.catalog;

  const brandNames = Object.keys(cat.brands);
  populateSelect(document.getElementById("brandSelect"), brandNames, "Audi");
  populateSelect(document.getElementById("fuelSelect"), cat.fuel_types, "Gasoline");
  populateSelect(document.getElementById("txSelect"), cat.transmissions, "Automatic");
  populateSelect(document.getElementById("colorSelect"), cat.colors, "White");

  const presetWrap = document.getElementById("presetButtons");
  cat.presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.textContent = p.label;
    btn.addEventListener("click", () => loadPreset(p));
    presetWrap.appendChild(btn);
  });

  renderBenchmarks(appMetadata.benchmarks, appMetadata.best_model);
  renderFeatureImportances(appMetadata.feature_importances || []);
  applyTranslations();

  document.getElementById("brandSelect").addEventListener("change", (e) => {
    syncModelsForBrand(e.target.value, true);
  });
  document.getElementById("modelInput").addEventListener("change", (e) => {
    applyModelDefaults(document.getElementById("brandSelect").value, e.target.value);
  });

  if (cat.presets.length > 0) {
    loadPreset(cat.presets[0]);
  }
}

document.getElementById("predictForm").addEventListener("submit", submitPrediction);

document.getElementById("langToggle").addEventListener("click", () => {
  currentLang = currentLang === "tr" ? "en" : "tr";
  applyTranslations();
});

document.querySelectorAll(".unit-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const targetUnit = btn.dataset.unit;
    if (targetUnit === distanceUnit) return;
    const input = document.getElementById("milageInput");
    const val = Number(input.value) || 0;
    input.value = targetUnit === "km" ? Math.round(val * 1.60934) : Math.round(val / 1.60934);
    distanceUnit = targetUnit;
    document.querySelectorAll(".unit-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
    const target = btn.dataset.tab;
    document.getElementById("tabBenchmarks").hidden = target !== "tabBenchmarks";
    document.getElementById("tabImportance").hidden = target !== "tabImportance";
  });
});

initPanel();
