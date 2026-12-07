def predict_image(image, model=None):
    """
    Predict normal or abnormal image.
    Model will be connected later.
    """

    if model is None:
        return {
            "prediction": "Model not available",
            "confidence": None
        }

    # Actual prediction logic will be added
    # after receiving the trained CNN model.

    return {
        "prediction": "Model loaded",
        "confidence": None
    }