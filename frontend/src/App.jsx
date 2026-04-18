import React, { useState, useRef, useEffect } from "react";
import axios from "axios";
import {
  Upload,
  Brain,
  Database,
  Download,
  Activity,
  Lock,
  Trash2,
  MessageSquare,
  Send,
  Bot,
  User,
  ShieldCheck,
  Lightbulb,
  FileText,
  Shield,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  BarChart3,
  Sliders,
  Eye,
  ChevronDown,
  ChevronUp,
  Zap,
  TrendingUp,
  HardDrive,
  RefreshCw,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

const API = "http://localhost:8000";

// --- Risk Badge Component ---
function RiskBadge({ risk, status }) {
  const colors = {
    Low: "bg-emerald-100 text-emerald-700 border-emerald-200",
    Medium: "bg-amber-100 text-amber-700 border-amber-200",
    High: "bg-red-100 text-red-700 border-red-200",
    Unknown: "bg-slate-100 text-slate-500 border-slate-200",
  };
  const icons = {
    PASS: <CheckCircle2 size={12} />,
    WARNING: <AlertTriangle size={12} />,
    FAIL: <XCircle size={12} />,
    ERROR: <AlertTriangle size={12} />,
  };
  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-bold border ${colors[risk] || colors.Unknown}`}>
      {icons[status]} {risk}
    </span>
  );
}

// --- Privacy Results Panel ---
function PrivacyPanel({ privacy }) {
  if (!privacy) return null;
  const tests = [
    { key: "membership_inference", label: "Membership Inference", icon: <Eye size={16} /> },
    { key: "linkage_attack", label: "Linkage Attack", icon: <Shield size={16} /> },
    { key: "attribute_inference", label: "Attribute Inference", icon: <ShieldCheck size={16} /> },
  ];
  return (
    <div className="bg-white p-6 rounded-2xl border shadow-sm animate-fade-in-up">
      <div className="flex items-center justify-between mb-4">
        <h3 className="font-bold text-slate-800 flex items-center gap-2">
          <Shield size={18} className="text-indigo-500" /> Adversarial Privacy Tests
        </h3>
        <RiskBadge risk={privacy.overall_risk} status={privacy.overall_status} />
      </div>
      <div className="space-y-3">
        {tests.map((t) => {
          const result = privacy[t.key];
          if (!result) return null;
          return (
            <div key={t.key} className="bg-slate-50 rounded-xl p-4 flex items-start justify-between gap-3">
              <div className="flex-1">
                <div className="flex items-center gap-2 mb-1">
                  {t.icon}
                  <span className="font-semibold text-sm text-slate-700">{t.label}</span>
                </div>
                <p className="text-xs text-slate-500 leading-relaxed">{result.detail}</p>
              </div>
              <RiskBadge risk={result.risk} status={result.status} />
            </div>
          );
        })}
      </div>
    </div>
  );
}

// --- Bias Results Panel ---
function BiasPanel({ bias }) {
  if (!bias) return null;
  const [expanded, setExpanded] = useState(false);
  const visibleCols = expanded ? bias.columns : (bias.columns || []).slice(0, 3);
  return (
    <div className="bg-white p-6 rounded-2xl border shadow-sm animate-fade-in-up">
      <div className="flex items-center justify-between mb-4">
        <h3 className="font-bold text-slate-800 flex items-center gap-2">
          <BarChart3 size={18} className="text-purple-500" /> Bias Detection Report
        </h3>
        <RiskBadge risk={bias.overall_bias} status={bias.overall_status} />
      </div>
      <p className="text-sm text-slate-500 mb-3">{bias.summary}</p>
      <div className="space-y-2">
        {visibleCols.map((col, i) => (
          <div key={i} className="flex items-center justify-between bg-slate-50 rounded-lg px-3 py-2">
            <div>
              <span className="font-semibold text-sm text-slate-700">{col.column}</span>
              <span className="text-xs text-slate-400 ml-2">({col.type})</span>
            </div>
            <RiskBadge risk={col.bias_level} status={col.status} />
          </div>
        ))}
      </div>
      {bias.columns && bias.columns.length > 3 && (
        <button onClick={() => setExpanded(!expanded)} className="mt-3 text-xs text-indigo-600 font-bold flex items-center gap-1 hover:underline">
          {expanded ? <><ChevronUp size={14} /> Show Less</> : <><ChevronDown size={14} /> Show All {bias.columns.length} Columns</>}
        </button>
      )}
    </div>
  );
}

// --- DP Report Panel ---
function DPPanel({ dp }) {
  if (!dp) return null;
  const levelColors = {
    "Maximum Privacy": "text-emerald-600 bg-emerald-50",
    "Strong Privacy": "text-blue-600 bg-blue-50",
    "Moderate Privacy": "text-amber-600 bg-amber-50",
    "Minimal Privacy": "text-red-600 bg-red-50",
  };
  return (
    <div className="bg-white p-6 rounded-2xl border shadow-sm animate-fade-in-up">
      <h3 className="font-bold text-slate-800 flex items-center gap-2 mb-3">
        <Sliders size={18} className="text-cyan-500" /> Differential Privacy Report
      </h3>
      <div className={`inline-block px-3 py-1 rounded-lg text-sm font-bold mb-2 ${levelColors[dp.privacy_level] || "text-slate-600 bg-slate-50"}`}>
        ε = {dp.epsilon} — {dp.privacy_level}
      </div>
      <p className="text-sm text-slate-500 leading-relaxed">{dp.description}</p>
      <p className="text-xs text-slate-400 mt-2">{dp.columns_affected} numeric column(s) had noise injected.</p>
    </div>
  );
}

// --- Per-Column Fidelity Panel ---
function ColumnFidelityPanel({ scores }) {
  if (!scores || Object.keys(scores).length === 0) return null;
  return (
    <div className="bg-white p-6 rounded-2xl border shadow-sm animate-fade-in-up">
      <h3 className="font-bold text-slate-800 flex items-center gap-2 mb-4">
        <TrendingUp size={18} className="text-green-500" /> Per-Column Fidelity
      </h3>
      <div className="space-y-2">
        {Object.entries(scores).map(([col, score]) => (
          <div key={col} className="flex items-center gap-3">
            <span className="text-sm font-medium text-slate-600 w-32 truncate" title={col}>{col}</span>
            <div className="flex-1 bg-slate-100 rounded-full h-2.5 overflow-hidden">
              <div
                className={`h-2.5 rounded-full transition-all duration-700 ${score >= 80 ? "bg-emerald-500" : score >= 60 ? "bg-amber-500" : "bg-red-500"}`}
                style={{ width: `${Math.min(score, 100)}%` }}
              />
            </div>
            <span className="text-xs font-bold text-slate-500 w-12 text-right">{score}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}


// ==========================================
// MAIN APP
// ==========================================
function App() {
  const [file, setFile] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [aiData, setAiData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingText, setLoadingText] = useState("");
  const [backendStatus, setBackendStatus] = useState("Initializing...");
  const [backendProgress, setBackendProgress] = useState(0);

  // Chat State
  const [chatOpen, setChatOpen] = useState(false);
  const [messages, setMessages] = useState([
    { role: "bot", text: "Hello! Upload a dataset and I will analyze it for privacy risks." },
  ]);
  const [inputMsg, setInputMsg] = useState("");
  const chatEndRef = useRef(null);

  // Settings
  const [rowsToGenerate, setRowsToGenerate] = useState(1000);
  const [modelType, setModelType] = useState("hybrid");
  const [frozenCols, setFrozenCols] = useState({});
  const [removedCols, setRemovedCols] = useState({});
  const [epsilon, setEpsilon] = useState(0);
  const [results, setResults] = useState(null);

  // Active tab for results
  const [activeTab, setActiveTab] = useState("overview");

  // Saved Models State
  const [savedModels, setSavedModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [savedRows, setSavedRows] = useState(1000);
  const [showSavedModels, setShowSavedModels] = useState(false);
  const [savedLoading, setSavedLoading] = useState(false);

  // Auto-scroll chat
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // --- REAL-TIME BACKEND POLLER ---
  useEffect(() => {
    let interval;
    if (loading && analysis?.filename && loadingText === "Initializing Synthetic Data Engine...") {
      interval = setInterval(async () => {
        try {
          const res = await axios.get(`${API}/status/${analysis.filename}`);
          setBackendStatus(res.data.step);
          setBackendProgress(res.data.progress);
        } catch (error) {
          console.error("Status fetch error", error);
        }
      }, 1500);
    } else {
      setBackendProgress(0);
      setBackendStatus("Initializing...");
    }
    return () => clearInterval(interval);
  }, [loading, analysis?.filename, loadingText]);

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setLoadingText("Scanning CSV Structure...");
    setResults(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await axios.post(`${API}/upload`, formData);
      setAnalysis(res.data);
      setRowsToGenerate(res.data.recommended_rows);

      setLoadingText("Consulting Gemini AI Brain...");
      const aiRes = await axios.post(`${API}/analyze_ai`, { filename: res.data.filename });

      try {
        const parsedAI = JSON.parse(aiRes.data.ai_response);
        setAiData(parsedAI);
        if (parsedAI.recommended_epsilon) {
          setEpsilon(parseFloat(parsedAI.recommended_epsilon));
        }
        setMessages((prev) => [
          ...prev,
          { role: "bot", text: `I've analyzed ${res.data.filename}. It looks like ${parsedAI.dataset_topic}. Check the dashboard for my recommendations!` },
        ]);
      } catch (e) {
        console.error("JSON Parse Error", e);
        setAiData({
          dataset_topic: "Complex Dataset",
          model_recommendation: "Hybrid Model",
          privacy_constraints: "Could not parse specific details.",
          recommended_epsilon: 1.0,
          column_classifications: {},
        });
      }
    } catch (err) {
      alert("Upload failed: " + err.message);
    } finally {
      setLoading(false);
      setLoadingText("");
    }
  };

  const sendChat = async () => {
    if (!inputMsg) return;
    const userText = inputMsg;
    setMessages((prev) => [...prev, { role: "user", text: userText }]);
    setInputMsg("");

    try {
      const res = await axios.post(`${API}/chat`, { filename: analysis.filename, message: userText });
      setMessages((prev) => [...prev, { role: "bot", text: res.data.response }]);
    } catch (err) {
      setMessages((prev) => [...prev, { role: "bot", text: "AI Connection Error." }]);
    }
  };

  const handleGenerate = async () => {
    setLoading(true);
    setLoadingText("Initializing Synthetic Data Engine...");

    const frozenList = Object.keys(frozenCols).filter((k) => frozenCols[k]);
    const removedList = Object.keys(removedCols).filter((k) => removedCols[k]);

    try {
      const res = await axios.post(`${API}/generate_advanced`, {
        filename: analysis.filename,
        model_type: modelType,
        rows: parseInt(rowsToGenerate),
        frozen_cols: frozenList,
        removed_cols: removedList,
        epsilon: parseFloat(epsilon),
      });

      setResults(res.data);
      setLoadingText("Generation Complete!");
      setActiveTab("overview");

      setMessages((prev) => [
        ...prev,
        { role: "bot", text: `Success! Generated ${rowsToGenerate} rows using ${modelType.toUpperCase()}. Fidelity: ${res.data.accuracy_score}%. Check the Results Dashboard!` },
      ]);
    } catch (err) {
      alert("Generation Failed: " + (err.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  };

  const toggleFreeze = (col) => setFrozenCols((p) => ({ ...p, [col]: !p[col] }));
  const toggleRemove = (col) => setRemovedCols((p) => ({ ...p, [col]: !p[col] }));

  // --- SAVED MODEL FUNCTIONS ---
  const fetchSavedModels = async () => {
    try {
      const res = await axios.get(`${API}/saved_models`);
      setSavedModels(res.data.models || []);
      if (res.data.models?.length > 0) {
        setSelectedModel(res.data.models[0].name);
      }
      setShowSavedModels(true);
    } catch (err) {
      alert("Failed to fetch saved models: " + err.message);
    }
  };

  const handleGenerateFromModel = async () => {
    if (!selectedModel) return;
    setLoading(true);
    setSavedLoading(true);
    setLoadingText("Initializing Synthetic Data Engine...");
    setBackendStatus("Loading saved model...");
    setBackendProgress(10);

    try {
      const res = await axios.post(`${API}/generate_from_model`, {
        model_name: selectedModel,
        rows: parseInt(savedRows),
      });

      setResults(res.data);
      setLoadingText("Generation Complete!");
      setActiveTab("overview");

      setMessages((prev) => [
        ...prev,
        { role: "bot", text: `Generated ${savedRows} rows from saved model '${selectedModel}' — no retraining needed! Fidelity: ${res.data.accuracy_score}%` },
      ]);
    } catch (err) {
      alert("Generation Failed: " + (err.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
      setSavedLoading(false);
    }
  };

  const getColClassification = (colName) => {
    if (!aiData?.column_classifications) return null;
    return aiData.column_classifications[colName];
  };

  const classificationColors = {
    identifier: "bg-red-100 text-red-700",
    quasi_identifier: "bg-amber-100 text-amber-700",
    sensitive: "bg-purple-100 text-purple-700",
    non_sensitive: "bg-slate-100 text-slate-500",
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-indigo-50/30 text-slate-900 p-4 md:p-6 relative">

      {/* === GENERATION LOADING OVERLAY === */}
      {loading && loadingText === "Initializing Synthetic Data Engine..." && (
        <div className="fixed inset-0 bg-slate-900/80 backdrop-blur-sm z-50 flex flex-col items-center justify-center">
          <div className="bg-white p-10 rounded-3xl shadow-2xl max-w-md w-full text-center border-t-4 border-indigo-600">
            <Brain className="mx-auto text-indigo-600 mb-6 animate-pulse" size={64} />
            <h2 className="text-2xl font-black text-slate-800 mb-2">Synthesizing Data</h2>
            <div className="w-full bg-slate-100 rounded-full h-3 mb-2 overflow-hidden">
              <div className="bg-gradient-to-r from-indigo-500 to-purple-500 h-3 rounded-full transition-all duration-1000 ease-out" style={{ width: `${backendProgress}%` }} />
            </div>
            <p className="text-right text-xs font-bold text-indigo-600 mb-4">{backendProgress}%</p>
            <p className="text-sm font-bold text-slate-500 uppercase tracking-widest h-10 transition-all">
              {backendStatus}
            </p>
          </div>
        </div>
      )}

      {/* === HEADER === */}
      <header className="max-w-7xl mx-auto mb-6 flex justify-between items-center">
        <h1 className="text-2xl font-black text-slate-800 flex items-center gap-3">
          <div className="bg-gradient-to-br from-indigo-600 to-purple-600 p-2 rounded-xl">
            <Database className="text-white" size={22} />
          </div>
          SynData Guard
          <span className="text-[10px] bg-gradient-to-r from-indigo-100 to-purple-100 text-indigo-700 px-2.5 py-1 rounded-full font-black tracking-wider uppercase">
            v2.0
          </span>
        </h1>
        <button
          onClick={() => setChatOpen(!chatOpen)}
          className="bg-slate-900 text-white px-4 py-2.5 rounded-xl font-bold flex items-center gap-2 hover:bg-slate-800 transition-all shadow-lg shadow-slate-900/20"
        >
          <MessageSquare size={18} /> {chatOpen ? "Close Chat" : "AI Assistant"}
        </button>
      </header>

      <main className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* ==================== LEFT PANEL ==================== */}
        <div className="lg:col-span-4 space-y-5">
          {/* Upload Card */}
          <div className="bg-white p-6 rounded-2xl border shadow-sm">
            <h2 className="font-bold mb-4 flex gap-2 items-center">
              <Upload size={20} className="text-blue-500" /> Data Source
            </h2>
            <div className="border-2 border-dashed border-slate-200 rounded-xl p-4 text-center hover:border-indigo-300 transition-colors cursor-pointer mb-4">
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setFile(e.target.files[0])}
                className="block w-full text-sm text-slate-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-bold file:bg-indigo-50 file:text-indigo-600 hover:file:bg-indigo-100 cursor-pointer"
                id="file-upload"
              />
            </div>
            <button
              onClick={handleUpload}
              disabled={loading || !file}
              className="w-full bg-gradient-to-r from-slate-900 to-slate-800 text-white py-3 rounded-xl font-bold hover:from-slate-800 hover:to-slate-700 transition-all disabled:opacity-50 shadow-lg shadow-slate-900/20"
            >
              {loading && loadingText !== "Initializing Synthetic Data Engine..." ? loadingText : "Upload & Analyze"}
            </button>
          </div>

          {/* Saved Models Card */}
          <div className="bg-white p-6 rounded-2xl border shadow-sm">
            <h2 className="font-bold mb-4 flex gap-2 items-center">
              <HardDrive size={20} className="text-emerald-500" /> Saved Models
            </h2>
            <button
              onClick={fetchSavedModels}
              className="w-full bg-gradient-to-r from-emerald-500 to-green-500 text-white py-3 rounded-xl font-bold hover:from-emerald-600 hover:to-green-600 transition-all flex items-center justify-center gap-2 shadow-lg shadow-green-200 mb-3"
            >
              <RefreshCw size={16} /> Load Saved Models
            </button>

            {showSavedModels && savedModels.length === 0 && (
              <p className="text-sm text-slate-400 text-center py-2">No saved models found. Train a model first!</p>
            )}

            {showSavedModels && savedModels.length > 0 && (
              <div className="space-y-3 animate-fade-in-up">
                <div className="max-h-48 overflow-y-auto space-y-2 pr-1">
                  {savedModels.map((m) => (
                    <div
                      key={m.name}
                      onClick={() => setSelectedModel(m.name)}
                      className={`p-3 rounded-xl border-2 cursor-pointer transition-all ${
                        selectedModel === m.name
                          ? "border-emerald-500 bg-emerald-50 shadow-md shadow-emerald-100"
                          : "border-slate-100 bg-slate-50 hover:border-slate-200"
                      }`}
                    >
                      <div className="flex justify-between items-center">
                        <span className="font-bold text-sm text-slate-700 truncate" title={m.name}>{m.name}</span>
                        <span className="text-xs text-slate-400">{m.file_size_mb} MB</span>
                      </div>
                      <div className="flex justify-between items-center mt-1">
                        <span className="text-[10px] text-slate-400 font-mono">{m.sha256}</span>
                        <span className="text-[10px] text-slate-400">{m.modified_date}</span>
                      </div>
                    </div>
                  ))}
                </div>

                <div>
                  <label className="block text-xs font-black text-slate-400 uppercase mb-1 tracking-wider">Rows to Generate</label>
                  <input
                    type="number"
                    value={savedRows}
                    onChange={(e) => setSavedRows(e.target.value)}
                    className="bg-slate-50 border border-slate-200 text-slate-700 text-sm rounded-xl focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500 w-full p-2.5 outline-none font-bold transition-all"
                  />
                </div>

                <button
                  onClick={handleGenerateFromModel}
                  disabled={loading || !selectedModel}
                  className="w-full bg-gradient-to-r from-indigo-600 to-purple-600 text-white py-3 rounded-xl font-bold hover:from-indigo-700 hover:to-purple-700 transition-all flex items-center justify-center gap-2 shadow-lg shadow-indigo-200 disabled:opacity-50"
                >
                  <Zap size={16} /> Generate from Saved Model
                </button>
              </div>
            )}
          </div>

          {/* AI Intelligence Cards */}
          {aiData && (
            <div className="space-y-4 animate-fade-in-up">
              <div className="bg-white p-5 rounded-xl border-l-4 border-purple-500 shadow-sm">
                <h3 className="text-xs font-bold text-slate-400 uppercase flex items-center gap-2 mb-2">
                  <FileText size={14} /> Dataset Context
                </h3>
                <p className="font-bold text-slate-800 text-sm leading-relaxed">{aiData.dataset_topic}</p>
              </div>
              <div className="bg-white p-5 rounded-xl border-l-4 border-blue-500 shadow-sm">
                <h3 className="text-xs font-bold text-slate-400 uppercase flex items-center gap-2 mb-2">
                  <Lightbulb size={14} /> AI Strategy
                </h3>
                <p className="text-sm text-slate-600">{aiData.model_recommendation}</p>
              </div>
              <div className="bg-white p-5 rounded-xl border-l-4 border-red-500 shadow-sm">
                <h3 className="text-xs font-bold text-slate-400 uppercase flex items-center gap-2 mb-2">
                  <ShieldCheck size={14} /> Privacy Watchlist
                </h3>
                <p className="text-sm text-red-600 font-medium bg-red-50 p-2 rounded-lg">
                  {typeof aiData.privacy_constraints === 'object' 
                    ? JSON.stringify(aiData.privacy_constraints) 
                    : aiData.privacy_constraints}
                </p>
              </div>
              {aiData.recommended_epsilon && (
                <div className="bg-white p-5 rounded-xl border-l-4 border-cyan-500 shadow-sm">
                  <h3 className="text-xs font-bold text-slate-400 uppercase flex items-center gap-2 mb-2">
                    <Sliders size={14} /> Recommended ε
                  </h3>
                  <p className="text-2xl font-black text-cyan-600">{aiData.recommended_epsilon}</p>
                </div>
              )}
            </div>
          )}
        </div>

        {/* ==================== RIGHT PANEL ==================== */}
        <div className="lg:col-span-8">
          {results ? (
            // ==================== RESULTS DASHBOARD ====================
            <div className="space-y-5 animate-fade-in-up">
              {/* Tab Navigation */}
              <div className="bg-white rounded-2xl border shadow-sm p-1.5 flex gap-1">
                {[
                  { id: "overview", label: "Overview", icon: <Activity size={15} /> },
                  { id: "privacy", label: "Privacy", icon: <Shield size={15} /> },
                  { id: "bias", label: "Bias", icon: <BarChart3 size={15} /> },
                  { id: "columns", label: "Columns", icon: <TrendingUp size={15} /> },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`flex-1 flex items-center justify-center gap-2 py-2.5 rounded-xl text-sm font-bold transition-all ${
                      activeTab === tab.id
                        ? "bg-indigo-600 text-white shadow-lg shadow-indigo-200"
                        : "text-slate-500 hover:bg-slate-50"
                    }`}
                  >
                    {tab.icon} {tab.label}
                  </button>
                ))}
              </div>

              {/* OVERVIEW TAB */}
              {activeTab === "overview" && (
                <div className="space-y-5">
                  {/* Score + Summary */}
                  <div className="bg-white p-8 rounded-2xl border shadow-sm">
                    <div className="flex justify-between items-center mb-6">
                      <div>
                        <h2 className="text-2xl font-black text-slate-800 flex gap-2 items-center">
                          <Activity className="text-green-500" /> Generation Report
                        </h2>
                        <p className="text-sm text-slate-400 mt-1">
                          {results.model_type?.toUpperCase()} · {results.rows_generated} rows
                        </p>
                      </div>
                      <div className="text-right">
                        <p className="text-xs font-bold text-slate-400 uppercase">Fidelity Score</p>
                        <p className={`text-5xl font-black ${results.accuracy_score >= 80 ? "text-emerald-500" : results.accuracy_score >= 60 ? "text-amber-500" : "text-red-500"}`}>
                          {results.accuracy_score}%
                        </p>
                      </div>
                    </div>

                    {/* AI Summary */}
                    <div className="bg-gradient-to-r from-indigo-50 to-purple-50 p-6 rounded-xl border border-indigo-100 mb-6">
                      <div className="flex gap-4">
                        <Brain className="text-indigo-600 flex-shrink-0" size={28} />
                        <div>
                          <h3 className="font-bold text-indigo-900 mb-2">AI Analyst Summary</h3>
                          <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-line">{results.ai_summary}</p>
                        </div>
                      </div>
                    </div>

                    {/* AI Explanation */}
                    {results.ai_explanation && (
                      <div className="bg-slate-50 p-5 rounded-xl mb-6">
                        <h3 className="font-bold text-slate-700 mb-2 flex items-center gap-2 text-sm">
                          <Zap size={16} className="text-amber-500" /> AI Explanation
                        </h3>
                        <p className="text-sm text-slate-600 leading-relaxed">{results.ai_explanation}</p>
                      </div>
                    )}

                    {/* Histogram Chart */}
                    <div className="h-64 bg-slate-50 rounded-xl p-4">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={results.chart_data}>
                          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                          <XAxis dataKey="name" axisLine={false} tickLine={false} style={{ fontSize: "10px" }} />
                          <YAxis axisLine={false} tickLine={false} style={{ fontSize: "10px" }} />
                          <Tooltip contentStyle={{ borderRadius: "12px", border: "1px solid #e2e8f0", fontSize: "12px" }} />
                          <Legend />
                          <Bar dataKey="Real" fill="#94a3b8" name="Real Data" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="Synthetic" fill="#6366f1" name="Synthetic Data" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* DP Report (if applied) */}
                  <DPPanel dp={results.dp_report} />

                  {/* Download */}
                  <a
                    href={results.download_url}
                    className="w-full block text-center bg-gradient-to-r from-emerald-500 to-green-500 hover:from-emerald-600 hover:to-green-600 text-white py-4 rounded-xl font-bold shadow-lg shadow-green-200 transition-all"
                  >
                    <Download className="inline mr-2" size={18} /> Download Synthetic Dataset
                  </a>
                </div>
              )}

              {/* PRIVACY TAB */}
              {activeTab === "privacy" && (
                <PrivacyPanel privacy={results.privacy_results} />
              )}

              {/* BIAS TAB */}
              {activeTab === "bias" && (
                <BiasPanel bias={results.bias_results} />
              )}

              {/* COLUMNS TAB */}
              {activeTab === "columns" && (
                <ColumnFidelityPanel scores={results.per_column_scores} />
              )}

              {/* New Generation Button */}
              <button
                onClick={() => setResults(null)}
                className="w-full py-3 bg-white border-2 border-dashed border-slate-200 text-slate-500 rounded-xl font-bold hover:border-indigo-300 hover:text-indigo-600 transition-all"
              >
                ← Back to Column Manager
              </button>
            </div>
          ) : analysis ? (
            // ==================== COLUMN MANAGER + SETTINGS ====================
            <div className="bg-white rounded-2xl border shadow-sm overflow-hidden">
              <div className="p-4 bg-slate-50 border-b font-bold text-sm text-slate-500 uppercase flex justify-between">
                <span>Column Manager</span>
                <span>{analysis.columns.length} Cols Detected</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-white text-slate-400 text-xs uppercase">
                    <tr>
                      <th className="p-4">Name</th>
                      <th className="p-4">Type</th>
                      <th className="p-4">PII Risk</th>
                      <th className="p-4">AI Class</th>
                      <th className="p-4 text-center">Freeze</th>
                      <th className="p-4 text-center">Remove</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {analysis.columns.map((col) => {
                      const classification = getColClassification(col.name);
                      return (
                        <tr key={col.name} className={removedCols[col.name] ? "opacity-30 bg-slate-50" : "hover:bg-slate-50/50 transition-colors"}>
                          <td className="p-4 font-bold text-slate-700">{col.name}</td>
                          <td className="p-4">
                            <span className="text-xs bg-slate-100 text-slate-600 px-2 py-0.5 rounded-md font-medium">{col.type}</span>
                          </td>
                          <td className="p-4">
                            {col.pii_risk === "High" ? (
                              <span className="text-xs bg-red-100 text-red-700 px-2 py-0.5 rounded-full font-bold flex items-center gap-1 w-fit">
                                <AlertTriangle size={10} /> HIGH
                              </span>
                            ) : (
                              <span className="text-xs text-slate-400">None</span>
                            )}
                          </td>
                          <td className="p-4">
                            {classification ? (
                              <span className={`text-xs px-2 py-0.5 rounded-md font-medium ${classificationColors[classification] || ""}`}>
                                {classification}
                              </span>
                            ) : (
                              <span className="text-xs text-slate-300">—</span>
                            )}
                          </td>
                          <td className="p-4 text-center">
                            <button
                              onClick={() => toggleFreeze(col.name)}
                              disabled={removedCols[col.name]}
                              className={`p-2 rounded-lg transition-all ${frozenCols[col.name] ? "bg-indigo-600 text-white shadow-md shadow-indigo-200" : "bg-slate-100 text-slate-400 hover:bg-slate-200"}`}
                            >
                              <Lock size={16} />
                            </button>
                          </td>
                          <td className="p-4 text-center">
                            <button
                              onClick={() => toggleRemove(col.name)}
                              className={`p-2 rounded-lg transition-all ${removedCols[col.name] ? "bg-red-500 text-white shadow-md shadow-red-200" : "bg-slate-100 text-slate-400 hover:bg-slate-200"}`}
                            >
                              <Trash2 size={16} />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* GENERATION SETTINGS */}
              <div className="p-5 border-t border-slate-200 bg-white space-y-5">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  {/* Model Selector */}
                  <div>
                    <label className="block text-xs font-black text-slate-400 uppercase mb-2 tracking-wider">AI Engine</label>
                    <select
                      value={modelType}
                      onChange={(e) => setModelType(e.target.value)}
                      className="bg-slate-50 border border-slate-200 text-slate-700 text-sm rounded-xl focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 w-full p-3 outline-none font-bold cursor-pointer transition-all"
                    >
                      <option value="hybrid">🔀 Hybrid (Auto-Select)</option>
                      <option value="tvae">⚡ TVAE (Fast)</option>
                      <option value="ctgan">🧬 CTGAN (Complex)</option>
                      <option value="copulagan">🔗 CopulaGAN (Correlations)</option>
                      <option value="gaussian">📊 GaussianCopula (Simple)</option>
                      <option value="diffusion">🌀 Diffusion (TabDDPM)</option>
                      <option value="great">📝 GReaT (Text-Based)</option>
                      <option value="tabddpm">🔬 TabDDPM (Extended)</option>
                    </select>
                  </div>

                  {/* Rows */}
                  <div>
                    <label className="block text-xs font-black text-slate-400 uppercase mb-2 tracking-wider">Rows</label>
                    <input
                      type="number"
                      value={rowsToGenerate}
                      onChange={(e) => setRowsToGenerate(e.target.value)}
                      className="bg-slate-50 border border-slate-200 text-slate-700 text-sm rounded-xl focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 w-full p-3 outline-none font-bold transition-all"
                    />
                  </div>

                  {/* Estimated Time */}
                  <div className="flex flex-col justify-end">
                    <p className="text-xs font-black text-slate-400 uppercase tracking-wider mb-2">Est. Time</p>
                    <p className="text-lg font-black text-indigo-600">
                      ~{Math.max(1, Math.ceil(rowsToGenerate / 500))} min(s)
                    </p>
                  </div>
                </div>

                {/* Differential Privacy Slider */}
                <div className="bg-gradient-to-r from-cyan-50 to-blue-50 p-4 rounded-xl border border-cyan-100">
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs font-black text-slate-600 uppercase tracking-wider flex items-center gap-2">
                      <Sliders size={14} className="text-cyan-600" /> Differential Privacy (ε)
                    </label>
                    <span className="text-sm font-black text-cyan-700 bg-white px-3 py-1 rounded-lg shadow-sm">
                      {epsilon === 0 ? "OFF" : `ε = ${epsilon}`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="10"
                    step="0.1"
                    value={epsilon}
                    onChange={(e) => setEpsilon(parseFloat(e.target.value))}
                    className="w-full h-2 bg-gradient-to-r from-emerald-300 via-amber-300 to-red-300 rounded-lg appearance-none cursor-pointer accent-cyan-600"
                  />
                  <div className="flex justify-between text-[10px] text-slate-400 mt-1 font-bold">
                    <span>OFF</span>
                    <span>← More Private</span>
                    <span>Less Private →</span>
                  </div>
                </div>

                {/* Generate Button */}
                <button
                  onClick={handleGenerate}
                  disabled={loading}
                  className="w-full bg-gradient-to-r from-indigo-600 to-purple-600 text-white py-4 rounded-xl font-bold hover:from-indigo-700 hover:to-purple-700 transition-all flex items-center justify-center gap-3 shadow-lg shadow-indigo-200 disabled:opacity-50 pulse-glow"
                >
                  <Zap size={20} />
                  {loading && loadingText === "Initializing Synthetic Data Engine..." ? "Processing..." : "Generate Synthetic Data"}
                </button>
              </div>
            </div>
          ) : (
            // ==================== EMPTY STATE ====================
            <div className="bg-white p-12 rounded-2xl border-2 border-dashed border-slate-200 text-center text-slate-400 h-96 flex flex-col items-center justify-center">
              <div className="bg-gradient-to-br from-indigo-100 to-purple-100 p-6 rounded-3xl mb-6">
                <Brain size={48} className="text-indigo-500" />
              </div>
              <h3 className="text-xl font-bold text-slate-700 mb-2">Waiting for Data</h3>
              <p className="max-w-sm">Upload a CSV file to trigger the AI Analysis engine. Supports CTGAN, TVAE, CopulaGAN, Diffusion, GReaT & more.</p>
            </div>
          )}
        </div>
      </main>

      {/* ==================== CHAT WINDOW ==================== */}
      {chatOpen && (
        <div className="fixed bottom-6 right-6 w-96 h-[520px] bg-white rounded-2xl shadow-2xl border border-slate-200 flex flex-col overflow-hidden z-50 animate-fade-in-up">
          <div className="bg-gradient-to-r from-slate-900 to-slate-800 p-4 text-white font-bold flex justify-between items-center">
            <span className="flex items-center gap-2">
              <Bot size={18} className="text-green-400" /> AI Privacy Assistant
            </span>
            <button onClick={() => setChatOpen(false)} className="text-slate-400 hover:text-white transition-colors">
              ✕
            </button>
          </div>

          <div className="flex-1 p-4 overflow-y-auto space-y-3 bg-slate-50">
            {messages.map((m, i) => (
              <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                <div className={`max-w-[85%] p-3 rounded-2xl text-sm leading-relaxed shadow-sm ${
                  m.role === "user"
                    ? "bg-gradient-to-r from-indigo-600 to-purple-600 text-white rounded-br-none"
                    : "bg-white border border-slate-200 text-slate-700 rounded-bl-none"
                }`}>
                  {m.text}
                </div>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>

          <div className="p-4 bg-white border-t border-slate-100 flex gap-2">
            <input
              type="text"
              value={inputMsg}
              onChange={(e) => setInputMsg(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && sendChat()}
              placeholder="Ask about privacy, models, data..."
              className="flex-1 bg-slate-100 rounded-xl px-4 py-3 text-sm outline-none focus:ring-2 focus:ring-indigo-500 transition-all"
            />
            <button
              onClick={sendChat}
              className="bg-gradient-to-r from-indigo-600 to-purple-600 text-white p-3 rounded-xl hover:from-indigo-700 hover:to-purple-700 transition-all shadow-lg shadow-indigo-200"
            >
              <Send size={18} />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;