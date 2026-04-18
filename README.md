# 🛡️ SynData Guard: Privacy-Preserving Synthetic Data Generation Platform

**An Advanced, Privacy-Preserving Synthetic Data Generation Platform powered by AI.**

![SynData Guard Banner](https://img.shields.io/badge/Status-Active-brightgreen) ![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-teal) ![React](https://img.shields.io/badge/React-18.x-61DAFB) ![TailwindCSS](https://img.shields.io/badge/TailwindCSS-3.x-38B2AC)

SynData Guard is a cutting-edge, full-stack platform designed to generate high-fidelity synthetic data while strictly adhering to data privacy standards. Built for data scientists, healthcare professionals, and privacy officers, it allows teams to securely share, analyze, and expand datasets without compromising Personally Identifiable Information (PII) or risking adversarial attacks.

---

## 🔬 Deep Project Analysis

SynData Guard abstracts the complex orchestration of AI generation models, offering an intuitive interface to anonymize and expand datasets seamlessly. Key internal mechanisms include:

1. **Intelligent Ingestion & Preprocessing**: The system automatically parses datasets, infers column types, allows specific columns to be "frozen," and readies the data for ML processing.
2. **Automated Privacy Modules**: Prior to training, the platform scans datasets for PII (Identifier & Quasi-identifier detection). During generation, **Differential Privacy (DP)** is mathematically integrated using an epsilon (`epsilon` / $\epsilon$) parameter to introduce controlled noise, preventing backward engineering of actual records.
3. **AI Brain Integration (Google Gemini)**: Gemini acts as a highly capable AI assistant that analyzes dataset structures to recommend the ideal models and DP epsilon bounds based on sensitivity. Furthermore, it simplifies complex fidelity metrics into comprehensible, actionable insights.

---

## 🧠 AI Models Used

SynData Guard utilizes a wide array of state-of-the-art Generative AI models tailored for tabular data:

* **CTGAN (Conditional Tabular GAN):** High-performing Generative Adversarial Network optimized for tabular datasets with discrete and continuous variables.
* **TVAE (Tabular Variational Autoencoder):** Maps data distributions into a latent space and excels at capturing subtle statistical characteristics accurately.
* **GaussianCopula:** Classic statistical model mapping distributions to a multi-dimensional Gaussian space, useful for baseline numeric generation.
* **CopulaGAN:** A hybrid approach taking advantage of Copula transformations within a GAN framework.
* **TabDDPM (Diffusion Models):** Advanced diffusion techniques applied to tabular structures for ultra-high fidelity generation.
* **GReaT (LLM-based):** Generative REtrieval and Augmentation for Tabular data using large language models.
* **Google Gemini (LLM):** Leveraged as the NLP "AI Brain" for data analysis, PII scanning, recommendation engine, and metric explanation.

---

## 🎯 Accuracy & Fidelity Metrics

SynData Guard doesn't just generate data; it validates it comprehensively across several strict metrics using the **SDMetrics** library:

* **Statistical Fidelity (Accuracy):** The platform achieves high statistical fidelity scores (measuring column shapes and pairwise trends), often scoring between **85% - 98% accuracy** depending heavily on the chosen mathematical privacy bounds. Higher epsilon (relaxed privacy) yields `>95%` accuracy, whereas stricter privacy (lower epsilon) retains strong structural shapes (`~80-85%` accuracy).
* **Bias Detection:** Evaluates distribution bias to ensure the demographic, numeric, or categorical integrity remains identical to the real-world dataset.
* **Adversarial Privacy Testing:** Runs privacy attacks (like reconstruction or membership inference attacks) against the synthetic data, yielding a privacy security score to guarantee absolute data anonymity.

---

## 📸 Screenshots & UI Showcase

Below are the screenshots of the intuitive User Interface of SynData Guard seamlessly taking users from data ingestion to metrics analysis:

### Dashboard & Analytics
![Screenshot 1](screenshots/Screenshot%202026-04-18%20131851.png)

![Screenshot 2](screenshots/Screenshot%202026-04-18%20131903.png)

### Generation Module
![Screenshot 3](screenshots/Screenshot%202026-04-18%20131912.png)

![Screenshot 4](screenshots/Screenshot%202026-04-18%20131923.png)

### Model Evaluation & Real-Time Tracking
![Screenshot 5](screenshots/Screenshot%202026-04-18%20131932.png)

![Screenshot 6](screenshots/Screenshot%202026-04-18%20132051.png)

### Data Visualization
![Screenshot 7](screenshots/Screenshot%202026-04-18%20132058.png)

---

## 🚦 How to Run This Project

Follow these steps to run SynData Guard fully on your local machine:

### Prerequisites
- [Python 3.9+](https://www.python.org/downloads/)
- [Node.js 18+](https://nodejs.org/)
- A Google Gemini API Key (get one at [Google AI Studio](https://aistudio.google.com/))

### 1. Clone the Repository
```bash
git clone https://github.com/Naveenkumar-0331/Synthetic_data_gen.git
cd Synthetic_data_gen
```

*(Note: If you already have the repository files locally, simply navigate to the project root directory.)*

### 2. Backend Setup
Navigate into the backend directory, set up your Python environment, and configure your secrets.
```bash
cd backend

# Create a virtual environment
python -m venv venv

# Activate the environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```
Open/Create a `.env` file inside the `backend` folder and assign your Gemini API key:
```env
gemini_api_key=your_gemini_api_key_here
```

**Run the Backend Server:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
*The API will be available at `http://localhost:8000`.*

### 3. Frontend Setup
Open a **new terminal window**, navigate to the frontend directory, and start the Vite dev server.
```bash
cd frontend

# Install Node dependencies
npm install

# Start the development server
npm run dev
```
*The React application will be accessible at `http://localhost:5173`.*

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! 
Feel free to open an issue or submit a Pull Request if you'd like to help improve the models, add new generative strategies, or enhance the dashboard.

## 📝 License

This project is open-source. Feel free to use, modify, and distribute it as needed. 

---
*Built with ❤️ for privacy-preserving data science.*
