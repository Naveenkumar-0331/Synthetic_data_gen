# Course Project Report
on
**SynData Guard: Privacy-Preserving Synthetic Data Generation Platform**

to be submitted in partial fulfilling of the requirements for the course on
Artificial Intelligence – ISWE302L 
(B1 Slot)

by
T.GOPAL REDDY 23MIS0083
P.PREM 23MIS0102
S.KIRUBAKARAN 23MIS0332
K.BOOPATHI 23MIS0646

**SCHOOL OF COMPUTER SCIENCE ENGINEERING AND INFORMATION SYSTEMS**
Winter Semester 2025-2026

---

## TABLE OF CONTENTS
1. Abstract
2. Introduction ……………………………………………………………. 01
3. Review 1…..………………....………………………………….……… 04
4. Final Review …………………………………………….……………... 06
5. Conclusion ………………………………………………………....…… 11
6. References ………………………………………………………………. 12

---

## ABSTRACT
Artificial Intelligence (AI) and Machine Learning (ML) have become integral technologies in modern computing, driving innovations in healthcare, finance, and business intelligence. However, training robust AI models requires massive amounts of data, which often contains Personally Identifiable Information (PII). Sharing such sensitive data poses severe privacy risks and violates strict data protection regulations like GDPR and HIPAA. To address this challenge, this project proposes the development of **SynData Guard**, an advanced, privacy-preserving synthetic data generation platform.

The main objective of this project is to design a powerful and intelligent web-based application that allows data scientists and privacy officers to generate high-fidelity synthetic data while strictly adhering to data privacy standards. The system integrates state-of-the-art generative AI concepts—including CTGAN, TVAE, GaussianCopulas, and TabDDPM (Diffusion models)—to create artificial datasets that retain the deep statistical properties of the original data without exposing any real user records. 

Furthermore, the system leverages Google Gemini as an "AI Brain" to offer intelligent recommendations on generative models based on dataset sensitivity, scan for PII, and provide simple explanations of complex evaluation metrics. It also ensures mathematical privacy bounds by injecting Differential Privacy (DP), and thoroughly evaluates the generated data using advanced fidelity and bias metrics. Implemented with a modern React frontend and a FastAPI Python backend, SynData Guard improves accessibility to privacy-preserving data science, making it fast, secure, and intuitive to safely share, analyze, and expand datasets.

## 1. INTRODUCTION
Artificial Intelligence (AI) has significantly transformed modern software systems and analytical domains. AI technologies enable machines to analyze large amounts of information, recognize hidden patterns, and make intelligent decisions. Over the past decade, AI has become an integral part of many applications, from healthcare diagnostics to financial fraud detection. However, the success of these systems relies heavily on access to massive, high-quality datasets. 

In today's data-driven world, organizations face a critical bottleneck: the data needed to train these intelligent systems often contains highly sensitive Personally Identifiable Information (PII). Sharing or utilizing this data freely can lead to severe privacy breaches, identity theft, and violations of stringent global privacy regulations such as the General Data Protection Regulation (GDPR) and the Health Insurance Portability and Accountability Act (HIPAA). Traditional data anonymization techniques like masking or dropping columns are often insufficient, as they can easily be reverse-engineered or degrade the data's analytical value, making it useless for machine learning.

Synthetic data generation aims to solve this critical problem. Synthetic data is artificially generated data that mimics the statistical properties, relationships, and distributions of real-world data but does not contain any actual individual records. By analyzing the original dataset using Generative AI models, the system learns the underlying patterns and structure, allowing it to generate an entirely new, realistic dataset that is both mathematically safe and analytically useful.

The **SynData Guard** platform is designed to address the challenges faced by organizations when trying to utilize sensitive data safely. It provides an interactive, intelligent web platform where users can upload sensitive datasets and easily generate secure synthetic clones. Instead of struggling with complex local scripting or advanced cryptography, users benefit from an intuitive interface that guides them through the entire anonymization and generation process. 

The project integrates several advanced Artificial Intelligence and Machine Learning concepts to achieve its functionality:

**1. Generative AI Models:** The core engine leverages state-of-the-art models designed for tabular data generation. This includes Generative Adversarial Networks (CTGAN), Variational Autoencoders (TVAE), and modern Diffusion models (TabDDPM). These models map the original data distribution and generate new, highly realistic rows.

**2. Large Language Model (LLM) Integration:** An "AI Brain" powered by Google Gemini acts as an intelligent assistant. Natural Language Processing (NLP) is utilized not only to scan datasets for contextual PII, but also to allow users to "chat" directly with their dataset to gain insights. The LLM translates complex statistical model accuracy and privacy results into simple, actionable summaries for the user.

**3. Differential Privacy (DP):** To guarantee that no single real-world record can be reverse-engineered from the synthetic data, the system applies Differential Privacy. This mathematical framework introduces controlled statistical noise during the generation process, bounded by an "epsilon" parameter, ensuring absolute privacy mathematically.

**4. Advanced Fidelity and Bias Metrics:** The system evaluates how closely the synthetic data matches the real data through statistical similarity checks and distribution analysis, ensuring that the generated data remains highly useful for downstream machine learning tasks without introducing unintended biases.

SynData Guard is implemented as a modern full-stack web application. The frontend is built using React and Tailwind CSS, providing a dynamic, responsive user interface with rich data visualizations (Recharts/Chart.js). The backend utilizes FastAPI and Python, integrating heavy ML engineering libraries like PyTorch, Diffusers, and the Synthetic Data Vault (SDV) to handle the complex computations. 

The primary goal of this project is to demonstrate how advanced Generative AI and privacy-preserving techniques can be combined into a user-friendly platform. 

The main objectives of this project are:
• To design and develop an end-to-end synthetic data generation platform.
• To demonstrate the application of Generative Adversarial Networks (GANs) and Diffusion models in mimicking tabular data.
• To integrate Large Language Models (LLMs) for automated dataset analysis, model recommendations, and explainability.
• To ensure mathematical data security through Differential Privacy techniques.
• To provide an easy and accessible interface for data scientists to visualize fidelity, bias, and privacy metrics of their generated datasets.

Overall, SynData Guard highlights the potential of integrating generative models and privacy frameworks into modern web applications, unlocking the power of big data while preserving individual privacy.

## 2. REVIEW 1 
The first review stage of the project focused on problem identification, requirement analysis, and system design. The team analyzed the landscape of data sharing in AI and observed several critical limitations. Existing synthetic data tools are often highly fragmented, requiring advanced programming knowledge to run complex Python scripts. Furthermore, many open-source tools lack an intuitive interface to visualize the quality of the generated data or do not provide strict mathematical privacy guarantees like Differential Privacy.

After analyzing these limitations, the team proposed the development of **SynData Guard**. The main idea behind the project was to create a centralized, web-based platform that abstracts the complexities of AI generation models away from the user, allowing them to secure and expand datasets seamlessly.

During the initial stage, the team defined the overall system architecture and divided the system into multiple core modules. These modules include:

**1. Data Ingestion & Preprocessing Module**
This module handles user dataset uploads via the web interface. It parses CSV files, automatically infers column data types, and prepares the data for ML processing. It also handles the "freezing" of non-synthetic columns (e.g., maintaining exact original IDs if required).

**2. AI Generative Models Engine**
This is the core ML module. Based on user selection or AI recommendation, it trains deep learning models on the ingested data. It supports models like CTGAN, TVAE, GaussianCopula, and TabDDPM to generate synthetic datasets of varying sizes.

**3. Privacy & Security Module**
Before training, this module uses automated PII scanning to detect sensitive identifiers. During training, it injects epsilon-based Differential Privacy into the learning process. Post-generation, it conducts adversarial privacy testing to ensure no records have been memorized.

**4. AI Brain (LLM) Integration Module**
Powered by Google Gemini, this module analyzes the uploaded data structure to recommend the best generative model and DP (`epsilon`) settings. It also features a "Data Chat" allowing users to query metadata, and it creates simple, narrative summaries of the generated metrics.

**5. Metrics & Visualization Module**
After data is generated, this module (utilizing SDMetrics) calculates the statistical fidelity and distribution bias. These metrics are sent back to the React frontend, where they are dynamically rendered as charts and comprehensive reports.

During the first review, the team designed the system pipeline, set up the initial backend infrastructure using FastAPI, and scaffolded the React/Vite frontend. Initial testing was performed to ensure that basic CSV files could be uploaded and simple statistical models could generate rudimentary synthetic data.

## 3. FINAL REVIEW 
**Architecture of SynData Guard**

```mermaid
graph TD
    %% Frontend
    subgraph Frontend [Client / React]
        UI[User Interface & Dashboards]
        Viz[Data Visualizations]
    end

    %% Backend
    subgraph Backend [Server / FastAPI]
        API[RESTful API]
        
        %% ML Engine
        subgraph MLEngine [PyTorch / SDV Engine]
            Models[Generative Models: CTGAN, TVAE, TabDDPM]
            Eval[Fidelity & Bias Evaluation]
        end
        
        DP[Privacy & Security Module]
    end

    %% External APIs
    subgraph External [External Services]
        Gemini[Google Gemini API - LLM AI Brain]
    end

    %% Connections
    UI <-->|HTTP / JSON| API
    Viz <--> API
    API <--> DP
    API <--> MLEngine
    API <-->|Asynchronous Comm| Gemini
    DP --> Models
    Models --> Eval
```

The architecture follows a decoupled client-server model. The React frontend handles user interactions and visualizations, communicating via RESTful API to the FastAPI backend. The backend delegates intensive ML tasks to the PyTorch/SDV engine while asynchronously communicating with the Google Gemini API for LLM features. 

**SynData Guard Flowchart**

```mermaid
flowchart TD
    A[1. User Uploads Dataset] --> B[2. System Scans for PII & AI Recommends Models]
    B --> C[3. User Configures Generation\nSelects Model, DP Epsilon, Row Count]
    C --> D[4. Model Trains on Data]
    D --> E[5. System Generates Synthetic Rows]
    E --> F[6. Fidelity and Privacy Metrics are Evaluated]
    F --> G[7. User Reviews Visual Dashboards & AI Summary]
    G --> H[8. User Downloads Synthetic Dataset]
```

**Implementation and Execution snapshot of project:**

Index Page:
*(Insert snapshot of the SynData Guard landing/upload page)*

Dataset Analysis & Recommendations Step:
*(Insert snapshot showing AI PII detection and model recommendation)*

Generation Dashboard:
*(Insert snapshot of real-time generation progress and model selection)*

Metrics & AI Summary Output:
*(Insert snapshot of the Fidelity charts, Bias reports, and Gemini's generated explanation)*

## 4. CONCLUSION
SynData Guard successfully demonstrates the application of Generative Artificial Intelligence and rigorous cryptographic privacy techniques in a real-world web system. The project integrates state-of-the-art Generative Adversarial Networks, Diffusion models, Large Language Models, and Differential Privacy to create an intelligent, secure synthetic data generation platform.

The system empowers data scientists, healthcare professionals, and organizations to easily solve the data bottleneck problem. By producing high-fidelity synthetic data, organizations can safely share data, comply with privacy regulations, and train powerful downstream machine learning models without risking personal information exposure.

The platform shows how complex AI techniques can be abstracted behind a user-friendly interface to enhance data accessibility and improve secure decision-making processes. In the future, the system can be further improved by integrating capabilities to handle unstructured data (like images and text documents), advanced multi-table database generation, and real-time cloud-native model deployment.

## 5. REFERENCES
1. Goodfellow, I., et al. (2014). Generative adversarial nets. Advances in neural information processing systems, 27.
2. Dwork, C. (2008). Differential privacy: A survey of results. International conference on theory and applications of models of computation (pp. 1-19). Springer, Berlin, Heidelberg.
3. Patki, N., Wedge, R., & Veeramachaneni, K. (2016). The synthetic data vault. 2016 IEEE International Conference on Data Science and Advanced Analytics (DSAA) (pp. 399-410). IEEE.
4. Kotelnikov, A., et al. (2023). TabDDPM: Modelling Tabular Data with Diffusion Models. International Conference on Machine Learning (ICML).
5. Google DeepMind. (2024). Gemini: A Family of Highly Capable Multimodal Models.
