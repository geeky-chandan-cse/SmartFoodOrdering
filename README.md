# 🍔 AI Food Ordering System

An AI-powered food ordering backend built with FastAPI that provides intelligent food-related services using Machine Learning models.

---

# 🚀 Features

The system provides 4 AI-powered APIs:

| Feature                  | Endpoint                              | Description                                    |
| ------------------------ | ------------------------------------- | ---------------------------------------------- |
| Delivery Time Prediction | `POST /order/delivery-time`           | Predicts estimated delivery time in minutes    |
| Menu Recommendation      | `POST /menu/recommend`                | Recommends menu items based on previous orders |
| Fake Review Detection    | `POST /review/fake-or-real`           | Detects whether a review is genuine or fake    |
| Cuisine Classification   | `POST /restaurant/cuisine-classifier` | Identifies cuisine type from menu items        |

---

# 🏗️ Project Architecture

```bash
student-version/
├── app/
│   ├── api/                 # API route handlers
│   ├── services/            # Business logic layer
│   ├── models/              # ML model integrations
│   ├── ml/models/           # Trained .pkl models
│   ├── config.py
│   └── main.py
│
├── frontend/                # Frontend dashboard
│   ├── index.html
│   ├── index.css
│   └── index.js
│
├── requirements.txt
├── .env.example
└── README.md
```

---

# ⚙️ Tech Stack

## Backend

* Python
* FastAPI
* REST APIs
* Pydantic

## Machine Learning

* Scikit-learn
* TF-IDF Vectorization
* Recommendation Embeddings
* Pickle Serialization

## Frontend

* HTML
* CSS
* JavaScript

## Deployment & Infrastructure

* Docker
* Environment-based Configuration

---

# 🔄 Request Flow

```text
Frontend/User
      ↓
API Routes
      ↓
Service Layer
      ↓
ML Models
      ↓
Prediction/Classification Result
```

---

# 📦 Installation

## 1. Clone Repository

```bash
git clone <your-repository-url>
cd student-version
```

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

# 📥 Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔐 Environment Setup

Create a `.env` file:

```env
USE_AI_MODELS=False
```

After adding trained ML models:

```env
USE_AI_MODELS=True
```

---

# ▶️ Run the Server

```bash
python -m uvicorn app.main:app --reload
```

Backend Documentation:

```text
http://localhost:8000/docs
```

---

# 🤖 Machine Learning Models

## 1. Delivery Time Prediction

Predicts food delivery time using:

* Distance
* Weather
* Traffic Level
* Time of Day
* Vehicle Type
* Preparation Time
* Courier Experience

Suggested Model:

* Linear Regression

---

## 2. Menu Recommendation System

Recommends food items based on customer ordering history.

Suggested Approach:

* Recommendation Embeddings
* Similarity-based Recommendation Engine

---

## 3. Fake Review Detection

Classifies whether customer reviews are genuine or fake.

Suggested Models:

* Decision Tree
* Random Forest

Techniques Used:

* TF-IDF Vectorization
* Text Classification

---

## 4. Cuisine Classification

Identifies cuisine type using menu items.

Suggested Models:

* Neural Networks
* Text Classification Models

---

# 📂 ML Model Files

Place trained `.pkl` files inside:

```bash
app/ml/models/
```

Required model files:

| File Name                  | Purpose                        |
| -------------------------- | ------------------------------ |
| `delivery_model.pkl`       | Delivery time prediction model |
| `recommendation_model.pkl` | Recommendation embeddings      |
| `review_model.pkl`         | Fake review classification     |
| `cuisine_model.pkl`        | Cuisine classification         |

---

# 🧪 API Testing

## Swagger Docs

```text
http://localhost:8000/docs
```

---

## Example API Request

### Delivery Time Prediction

```json
{
  "distance_km": 5.5,
  "weather": "Rainy",
  "traffic_level": "Medium",
  "time_of_day": "Evening",
  "vehicle_type": "Scooter",
  "preparation_time_min": 15,
  "courier_experience_yrs": 2.5
}
```

---

# 🖥️ Frontend Dashboard

The project includes a frontend dashboard built with HTML, CSS, and JavaScript for:

* API testing
* Live predictions
* Real-time classification results
* Interactive UI

Open:

```text
frontend/index.html
```

in your browser after starting the backend server.

---

# 🔒 Security & Reliability

* Environment-based AI model switching
* Modular backend architecture
* Request validation using Pydantic
* Separation of API, service, and ML layers
* Serialized ML model loading using Pickle

---

# 📈 Future Improvements

* User authentication
* Order tracking
* Real-time notifications
* Cloud deployment
* Deep learning-based recommendations
* Redis caching
* Database integration
* Kubernetes deployment

---

# 👨‍💻 Author

Built with FastAPI, Machine Learning, and modern backend engineering practices.
