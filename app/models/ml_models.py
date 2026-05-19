"""
ML Model wrapper classes for inference

Each class loads a trained .pkl model file and provides prediction methods.
Students must implement the AI logic (marked with TODO) and provide their own .pkl files.

Use joblib.dump / joblib.load for sklearn estimators (TfidfVectorizer, LogisticRegression, etc.);
plain pickle can break class paths across environments.
"""
import pickle
import os
import pandas as pd
import joblib
from typing import Optional, List, Dict, Any
import numpy as np
from collections import Counter

def _load_sklearn_artifact(path: str):
    """Load dict or single estimator saved with joblib (preferred) or pickle."""
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)

class DeliveryTimeModel:
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.is_ai = False

        if model_path and os.path.exists(model_path):
            try:
                self.model = _load_sklearn_artifact(model_path)
                self.is_ai = True
            except (FileNotFoundError, pickle.UnpicklingError, ModuleNotFoundError) as e:
                print("e", e)

    def predict(self, distance_km: float, weather: str, traffic_level: str,
                time_of_day: str, vehicle_type: str, preparation_time_min: float,
                courier_experience_yrs: float) -> Dict[str, Any]:
   
        if self.is_ai and self.model:
            # Encode string parameters to integers corresponding to the LabelEncoder
                    # Use ORIGINAL string values, not encoded integers
            X = pd.DataFrame({
                "distance_km": [distance_km],
                "weather": [weather],  # Keep as "Clear", "Rainy", etc.
                "traffic_level": [traffic_level],  # Keep as "Low", "Medium", "High"
                "time_of_day": [time_of_day],  # Keep as "Morning", "Evening", etc.
                "vehicle_type": [vehicle_type],  # Keep as "Bike", "Scooter", "Car"
                "preparation_time_min": [preparation_time_min],
                "courier_experience_yrs": [courier_experience_yrs]
            })
            prediction = self.model.predict(X)[0]
            return {"time": round(float(prediction), 2), "model": "ai"}

        # Basic rule-based formula (DO NOT MODIFY - this is the fallback)
        base_time = preparation_time_min + (distance_km * 3)

        # Weather impact
        weather_multiplier = {
            "Clear": 1.0, "Windy": 1.1, "Foggy": 1.2,
            "Rainy": 1.3, "Snowy": 1.5
        }
        base_time *= weather_multiplier.get(weather, 1.0)

        # Traffic impact
        traffic_multiplier = {"Low": 1.0, "Medium": 1.25, "High": 1.5}
        base_time *= traffic_multiplier.get(traffic_level, 1.0)

        # Time of day impact
        if time_of_day in ["Evening", "Night"]:
            base_time *= 1.15

        # Vehicle type impact
        vehicle_multiplier = {"Bike": 0.85, "Scooter": 1.0, "Car": 1.1}
        base_time *= vehicle_multiplier.get(vehicle_type, 1.0)

        # Experienced couriers are faster
        if courier_experience_yrs >= 3:
            base_time *= 0.9
        elif courier_experience_yrs < 1:
            base_time *= 1.1

        return {"time": round(base_time, 2), "model": "basic"}

    def _encode_features(self, distance_km: float, weather: str, traffic_level: str,
                         time_of_day: str, vehicle_type: str, preparation_time_min: float,
                         courier_experience_yrs: float) -> List[float]:
        # Encode categorical features
        weather_encoding = {"Clear": 0, "Windy": 1, "Foggy": 2, "Rainy": 3, "Snowy": 4}
        traffic_encoding = {"Low": 0, "Medium": 1, "High": 2}
        time_encoding = {"Morning": 0, "Afternoon": 1, "Evening": 2, "Night": 3}
        vehicle_encoding = {"Bike": 0, "Scooter": 1, "Car": 2}

        encoded_features = [
            distance_km,
            weather_encoding.get(weather, 0),
            traffic_encoding.get(traffic_level, 0),
            time_encoding.get(time_of_day, 0),
            vehicle_encoding.get(vehicle_type, 1),
            preparation_time_min,
            courier_experience_yrs
        ]

        return encoded_features

class RecommendationModel:
    def __init__(self, model_path: Optional[str] = None):
        self.item_embeddings = None
        self.is_ai = False
        
        if model_path and os.path.exists(model_path):
            try:
                data = _load_sklearn_artifact(model_path)
                self.item_embeddings = data.get('embeddings', {})
                self.is_ai = True
            except Exception:
                pass
    
    def recommend(self, past_orders: List[str]) -> Dict[str, Any]:
        if self.is_ai and self.item_embeddings:
            return self._ai_recommend(past_orders)
        else:
            counter = Counter(past_orders)
            most_common = counter.most_common(1)[0]
            return {
                "item": most_common[0],
                "confidence": round(most_common[1] / len(past_orders), 2),
                "model": "basic",
                "reasoning": f"Most frequently ordered ({most_common[1]} times)"
            }
    
    def _ai_recommend(self, past_orders: List[str]) -> Dict[str, Any]:
        # ============================================================
        # TO DO: IMPLEMENT AI RECOMMENDATION (Students)
        # ============================================================
        # You have access to:
        #   - self.item_embeddings: dict of item similarities from .pkl
        #     Format: {"pizza": {"pasta": 0.8, "burger": 0.6}, ...}
        #   - past_orders: list of previously ordered items
        #
        # Steps:
        #   1. Look at the user's past orders
        #   2. Find similar items using self.item_embeddings
        #   3. Recommend the most similar item NOT already ordered
        #
        # Expected return format:
        #   {
        #       "item": "<recommended_item_name>",
        #       "confidence": <float between 0-1>,
        #       "model": "ai",
        #       "reasoning": "<why this was recommended>"
        #   }
        #
        # Fallback: if no recommendations found, return the most ordered item
        # ============================================================
        # Find the most similar item to past orders
        best_recommendation = None
        highest_similarity = -1

        for item, similarities in self.item_embeddings.items():
            if item in past_orders:
                continue
            
            # Calculate average similarity to all past orders
            item_similarities = [similarities.get(past_item, 0) for past_item in past_orders]
            avg_similarity = sum(item_similarities) / len(item_similarities) if item_similarities else 0
            
            if avg_similarity > highest_similarity:
                highest_similarity = avg_similarity
                best_recommendation = item

        if best_recommendation:
            return {
                "item": best_recommendation,
                "confidence": round(max(highest_similarity, 0), 2),
                "model": "ai",
                "reasoning": f"Similar to your past orders"
            }
        else:
            # Fallback if no recommendations found
            counter = Counter(past_orders)
            most_common = counter.most_common(1)[0]
            return {
                "item": most_common[0],
                "confidence": round(most_common[1] / len(past_orders), 2),
                "model": "ai",
                "reasoning": f"Most frequently ordered ({most_common[1]} times)"
            }


class ReviewClassifierModel:
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.is_ai = False

        if model_path and os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                self.is_ai = True
            except Exception as e:
                print("Model load error:", e)

    def classify(self, rating: float, review_text: str) -> Dict[str, Any]:
        if self.is_ai and self.model:

            # Recreate features exactly as during training
            review_length = len(review_text)
            word_count = len(review_text.split())
            exclamation_count = review_text.count("!")

            input_df = pd.DataFrame([{
                "review_text": review_text,
                "rating": rating,
                "review_length": review_length,
                "word_count": word_count,
                "exclamation_count": exclamation_count
            }])

            # Get probability of class 1 (genuine)
            prob = self.model.predict_proba(input_df)[0][1]

            return {
                "is_genuine": prob > 0.4,
                "confidence": round(float(prob), 2),
                "model": "ai"
            }

        # Basic rule-based classification (DO NOT MODIFY - this is the fallback)
        is_genuine = True
        confidence = 0.7
        reason = "Normal review"

        if len(review_text.split()) < 5:
            is_genuine = False
            confidence = 0.8
            reason = "Too short"
        elif review_text.count('!') > 5:
            is_genuine = False
            confidence = 0.75
            reason = "Too many exclamations"
        elif "best ever" in review_text.lower():
            is_genuine = False
            confidence = 0.7
            reason = "Generic superlatives"
        elif rating == 5 and len(review_text.split()) < 10:
            is_genuine = False
            confidence = 0.65
            reason = "Perfect rating with very short review"
        elif rating <= 1 and len(review_text.split()) < 10:
            is_genuine = False
            confidence = 0.65
            reason = "Extreme low rating with very short review"

        return {
            "is_genuine": is_genuine,
            "confidence": confidence,
            "model": "basic",
            "reason": reason
        }


class CuisineClassifierModel:
    KEYWORDS = {
        "Indian": ["paneer", "naan", "biryani", "curry", "dal", "tikka", "tandoori", "samosa", "dosa", "idli", "litti", "chokha", "chawal","bhaat", "khichdi"],
        "Chinese": ["noodles", "fried rice", "manchurian", "chowmein", "dumpling", "wonton", "spring roll"],
        "Italian": ["pizza", "pasta", "lasagna", "spaghetti", "ravioli", "tiramisu", "risotto", "bruschetta"],
        "Mexican": ["taco", "burrito", "quesadilla", "enchilada", "guacamole", "salsa", "nachos", "fajita"]
    }

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.vectorizer = None
        self.is_ai = False

        if model_path and os.path.exists(model_path):
            try:
                data = _load_sklearn_artifact(model_path)
                self.model = data.get('model')
                self.vectorizer = data.get('vectorizer')
                self.is_ai = True
            except (FileNotFoundError, pickle.UnpicklingError, ModuleNotFoundError) as e:
                print(
                    "Cuisine model load failed:",
                    e,
                    "| Re-save with joblib on Kaggle: joblib.dump({'model': clf, 'vectorizer': vec}, 'cuisine_model.pkl')",
                )

    def classify(self, menu_items: List[str]) -> Dict[str, Any]:
        if self.is_ai and self.model and self.vectorizer:
            menu_text = " ".join(menu_items)
            vectorized = self.vectorizer.transform([menu_text])
            prediction = self.model.predict(vectorized)[0]
            confidence = float(self.model.predict_proba(vectorized).max())

            return {
                "cuisine": prediction,
                "confidence": round(confidence, 2),
                "model": "ai"
            }

        # Basic keyword matching (DO NOT MODIFY - this is the fallback)
        scores = {cuisine: 0 for cuisine in self.KEYWORDS.keys()}
        matched = {cuisine: [] for cuisine in self.KEYWORDS.keys()}

        for item in menu_items:
            item_lower = item.lower()
            for cuisine, keywords in self.KEYWORDS.items():
                for keyword in keywords:
                    if keyword in item_lower:
                        scores[cuisine] += 1
                        matched[cuisine].append(keyword)

        best_cuisine = max(scores, key=lambda x: scores[x])
        total_matches = sum(scores.values())
        confidence = scores[best_cuisine] / total_matches if total_matches > 0 else 0.5

        return {
            "cuisine": best_cuisine,
            "confidence": round(confidence, 2),
            "model": "basic",
            "matched_keywords": list(set(matched[best_cuisine]))
        }
