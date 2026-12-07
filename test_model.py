from model_prediction import load_trained_model

try:
    print("Loading trained CNN model...")

    model = load_trained_model()

    print("Model loaded successfully!")

    print("\nModel summary:")
    model.summary()

except Exception as e:
    print("Model loading failed!")
    print("Error:", e)