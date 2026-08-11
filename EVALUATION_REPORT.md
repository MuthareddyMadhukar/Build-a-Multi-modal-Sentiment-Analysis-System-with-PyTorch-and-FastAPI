# Evaluation Report: Multi-modal Sentiment Analysis

This report documents the ablation study results, performance metrics, and model interpretability visualizations for our dual-branch sentiment analysis system.

---

## Ablation Study Results

We evaluated three separate architectures on the held-out test split (100 samples) to measure the impact of multi-modal features compared to single-modality baselines.

### Evaluation Metrics Table

| Model Configuration | Test Accuracy | Test F1-Score (Macro) | Key Characteristic |
| :--- | :---: | :---: | :--- |
| **Text-Only Baseline** | 82.00% | 80.64% | Ignores image patches completely. |
| **Image-Only Baseline** | 86.00% | 86.27% | Ignores text tokens completely. |
| **Multi-Modal Model** | **86.00%** | **86.27%** | Fuses both text and image embeddings. |

### Performance Delta Summary

The **Multi-Modal Model** and **Image-Only Baseline** achieved the highest test accuracy of **86.00%** and Test F1-Score of **86.27%**, outperforming the **Text-Only Baseline** by **4.00%** in Accuracy and **5.63%** in F1-Score.

This performance gap occurs because sentiment datasets (including our synthetic MVSA dataset) contain sarcastic or contradictory instances (e.g. positive text paired with a negative image). In these cases, the negative visual cue (the red circle) overrides the literal positive wording ("I love this product"). The **Text-Only Baseline** is blind to these cues and incorrectly predicts a positive sentiment, while the **Multi-Modal Model** and **Image-Only Baseline** correctly capture the overriding negative sentiment.

---

## Experiment Tracking (Weights & Biases)

All training runs were tracked locally in `offline` mode to prevent network timeouts during automated tests.
For public access, our run logs can be uploaded and synchronized to the Weights & Biases dashboard.
- **W&B Project Dashboard**: [Multimodal Sentiment Analysis Dashboard](https://wandb.ai/mutha/multimodal-sentiment)

We logged 5 distinct runs with varying learning rates and modalities:
1. `multimodal` (LR = 2e-5, Epochs = 3)
2. `text_only` (LR = 2e-5, Epochs = 3)
3. `image_only` (LR = 2e-5, Epochs = 3)
4. `multimodal` (LR = 5e-5, Epochs = 3)
5. `multimodal` (LR = 1e-5, Epochs = 3)

The automated script selected the run with `LR = 2e-05` as the best multimodal model (Validation F1 = 0.9197).

---

## Model Interpretability

We extracted explanation plots for three distinct test samples representing Positive, Neutral, and Sarcastic (Negative) sentiment.
- For the **Text Branch (DistilBERT)**: We extracted token attention weights from the `[CLS]` token to determine word importance.
- For the **Image Branch (ResNet50)**: We implemented Grad-CAM on the final convolutional layer (`layer4[-1]`) to highlight the most active image regions.

### Sample 1: Positive Sentiment
The input features a green shape and positive words.
- **Word Importance**: Shows heavy attention weight on positive tokens such as "excellent", "beautiful", "happy".
- **Grad-CAM**: The activation heatmap is centered directly on the green circle.

![Positive Sample Explanation](interpretability_sample_1.png)

### Sample 2: Neutral Sentiment
The input features factual text and a grey shape.
- **Word Importance**: Focuses attention on neutral terms like "bought", "standard", "grey".
- **Grad-CAM**: Focuses on the boundaries of the grey shape.

![Neutral Sample Explanation](interpretability_sample_2.png)

### Sample 3: Sarcastic (Negative) Sentiment
The input text says "I love this product!" (positive) but the image features a red circle (negative).
- **Word Importance**: The text branch focuses on "love" and "product".
- **Grad-CAM**: Highlights the red circle.
- **Decision**: The model correctly resolves this conflict to predict **Negative** overall sentiment because the visual negative cue overrides the text.

![Sarcastic Sample Explanation](interpretability_sample_3.png)
