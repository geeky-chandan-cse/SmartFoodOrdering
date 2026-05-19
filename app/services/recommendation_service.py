"""
Service layer for menu recommendation
"""
from typing import Optional
from app.models.ml_models import RecommendationModel
from app.models.schemas import MenuRecommendationRequest, MenuRecommendationResponse


class RecommendationService:
    def __init__(self, model_path: Optional[str] = None):
        self.model = RecommendationModel(model_path)
    
    def recommend_item(self, request: MenuRecommendationRequest) -> MenuRecommendationResponse:
        """Recommend next menu item based on past orders"""
        result = self.model.recommend(request.past_orders)
        # Ensure confidence_score is between 0 and 1
        confidence = min(1.0, max(0.0, result["confidence"]))
        return MenuRecommendationResponse(
            recommended_item=result["item"],
            confidence_score=confidence,
            model_used=result["model"],
            reasoning=result.get("reasoning")
        )
