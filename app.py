from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageOps
from torchvision import models, transforms


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_real_resnet18.pth"

DEVICE = torch.device("cpu")

IMAGE_SIZE = 128

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Initial threshold for confidence-based rejection.
# This value must be validated using unseen test images.
CONFIDENCE_THRESHOLD = 80.0


# ==========================================
# 2. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, class_names


# ==========================================
# 4. PREDICT DISEASE
# ==========================================

def predict_image(image, model, class_names):

    # Correct image orientation and color format.
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # Preprocess the uploaded image.
    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    # Generate predictions.
    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        top_count = min(3, len(class_names))

        top_probs, top_indices = torch.topk(
            probabilities,
            k=top_count,
            dim=1
        )

    # Prepare the top predictions.
    results = []

    for probability, index in zip(
        top_probs[0].tolist(),
        top_indices[0].tolist()
    ):

        results.append({
            "class_name": class_names[index],
            "confidence": probability * 100
        })

    # Check the highest confidence score.
    highest_confidence = results[0]["confidence"]

    # Reject predictions below the threshold.
    if highest_confidence < CONFIDENCE_THRESHOLD:

        return {
            "status": "uncertain",
            "highest_confidence": highest_confidence,
            "threshold": CONFIDENCE_THRESHOLD,
            "predictions": results
        }

    # Return the prediction when the threshold is met.
    return {
        "status": "prediction",
        "highest_confidence": highest_confidence,
        "threshold": CONFIDENCE_THRESHOLD,
        "predictions": results
    }


# ==========================================
# 5. STREAMLIT USER INTERFACE
# ==========================================

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Disease Detection")

st.write(
    "Upload a plant-leaf image to analyze the possible "
    "disease using a trained ResNet18 deep learning model."
)

st.info(
    "This application is experimental. Predictions should "
    "be verified before making agricultural treatment decisions."
)

st.caption(
    f"Initial confidence threshold: "
    f"{CONFIDENCE_THRESHOLD:.0f}%"
)


# ==========================================
# 6. LOAD MODEL
# ==========================================

try:

    with st.spinner("Loading the trained model..."):

        model, class_names = load_model()

    st.success("Model loaded successfully!")

    st.caption(
        f"Model: ResNet18 | "
        f"Available classes: {len(class_names)} | "
        f"Device: CPU"
    )

except Exception as error:

    st.error(
        f"Could not load the model: {error}"
    )

    st.stop()


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Choose a plant-leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:

        # Open and correct the uploaded image.
        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption=uploaded_file.name,
            use_container_width=True
        )

        # Run prediction when the button is clicked.
        if st.button(
            "Predict Disease",
            type="primary"
        ):

            with st.spinner(
                "Analyzing the uploaded image..."
            ):

                result = predict_image(
                    image,
                    model,
                    class_names
                )

            st.subheader("Prediction Results")

            # --------------------------------------
            # CASE 1: LOW CONFIDENCE
            # --------------------------------------

            if result["status"] == "uncertain":

                st.warning(
                    "⚠️ No Reliable Conclusion"
                )

                st.write(
                    "The model could not identify a disease "
                    "with sufficient confidence."
                )

                st.metric(
                    label="Highest Model Confidence",
                    value=(
                        f"{result['highest_confidence']:.2f}%"
                    )
                )

                st.write(
                    f"Required threshold: "
                    f"**{result['threshold']:.2f}%**"
                )

                st.info(
                    "Please try uploading a clearer image "
                    "showing the affected leaf. If the model "
                    "remains uncertain, consult an agricultural "
                    "expert."
                )

                # Show alternative predictions for debugging.
                with st.expander(
                    "View alternative predictions"
                ):

                    for rank, prediction in enumerate(
                        result["predictions"],
                        start=1
                    ):

                        st.write(
                            f"{rank}. "
                            f"{prediction['class_name'].replace('_', ' ')}"
                            f" — {prediction['confidence']:.2f}%"
                        )

            # --------------------------------------
            # CASE 2: CONFIDENCE MEETS THRESHOLD
            # --------------------------------------

            else:

                best_prediction = result["predictions"][0]

                disease_name = (
                    best_prediction["class_name"]
                    .replace("_", " ")
                )

                st.success(
                    "Prediction available"
                )

                st.markdown(
                    f"### Predicted Disease: {disease_name}"
                )

                st.metric(
                    label="Model Confidence",
                    value=(
                        f"{best_prediction['confidence']:.2f}%"
                    )
                )

                st.progress(
                    min(
                        max(
                            int(
                                round(
                                    best_prediction["confidence"]
                                )
                            ),
                            0
                        ),
                        100
                    )
                )

                st.write(
                    "The highest confidence score meets "
                    "the configured threshold."
                )

                # Display the top three predictions.
                st.subheader("Top 3 Predictions")

                for rank, prediction in enumerate(
                    result["predictions"],
                    start=1
                ):

                    prediction_name = (
                        prediction["class_name"]
                        .replace("_", " ")
                    )

                    st.write(
                        f"{rank}. {prediction_name} — "
                        f"{prediction['confidence']:.2f}%"
                    )

            # --------------------------------------
            # IMPORTANT DISCLAIMER
            # --------------------------------------

            st.caption(
                "Important: Model confidence is not a guarantee "
                "of correctness. Even predictions above the "
                "threshold can be wrong. Verify results against "
                "confirmed disease labels."
            )

    except Exception as error:

        st.error(
            f"Could not process the uploaded image: {error}"
        )
