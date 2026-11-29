# Defect detection with TensorFlow and SageMaker

A web app that looks at a product photo and says whether the product is defective, with a heatmap of where the model looked. The model is an EfficientNetV2-B0 fine-tuned in TensorFlow 2 on the [VisA dataset](https://registry.opendata.aws/visa/) and served from an Amazon SageMaker serverless endpoint.

Work in progress. The training notebook is in `notebooks/`; the app and the deployment script are on the way.
