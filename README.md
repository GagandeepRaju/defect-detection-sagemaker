# Defect detection with TensorFlow and SageMaker

A web app that looks at a product photo and answers one question: is this product defective? It also shows a heatmap of the regions that made the model suspicious.

**Live demo:** https://gagan.mmigm.com/defects/

![The app flagging a cashew from the test set as defective, with a heatmap over the damaged edge](docs/demo.jpg)

*A test-set sample in the app. The score and the heatmap are the live SageMaker endpoint's answer for this photo.*

The model is an EfficientNetV2-B0 fine-tuned in TensorFlow 2 on the [VisA dataset](https://registry.opendata.aws/visa/) (10,821 inspection photos of 12 products, each labelled normal or anomalous). It is served from an Amazon SageMaker serverless endpoint, and a small Flask API sits between the React frontend and the endpoint.

## How it works

```
Browser (React)  ──photo──▶  Flask API  ──JPEG bytes──▶  SageMaker serverless endpoint
                 ◀─verdict─             ◀─score + map──  (TensorFlow Serving, SavedModel)
```

1. **Training** (`notebooks/train_defect_classifier.ipynb`, runs in Google Colab). The notebook downloads VisA, splits it 70 / 15 / 15 by product and label, fine-tunes the network, picks the decision threshold on the validation set, and measures the result once on the test set.
2. **Export.** The notebook saves a TensorFlow SavedModel (through Keras's export archive) whose serving function takes raw JPEG or PNG bytes. Decoding and resizing happen inside the model, so no preprocessing code has to be kept in sync between training and serving. The function returns two things: the probability that the product is defective, and a class activation map (the last convolutional features weighted by the output layer). Before packaging, the notebook loads the export the way TensorFlow Serving does and checks that it gives the same scores as the model it just evaluated.
3. **Serving.** `deploy/deploy_endpoint.sh` uploads the model to S3 and creates a SageMaker serverless endpoint running AWS's TensorFlow Serving container. Serverless means there is no instance to pay for while nobody is using the demo.
4. **The app.** The Flask API shrinks each uploaded photo, sends it to the endpoint, and compares the score with the trained threshold. The React frontend draws the heatmap over the photo and shows the model's test results.

## What's in the repository

| Path | What it is |
| --- | --- |
| `notebooks/` | The Colab training notebook and the script that generates it, plus a one-off notebook that repackages a model from the notebook's first version |
| `backend/` | Flask API: image handling, the SageMaker call, rate limits, tests |
| `frontend/` | React and TypeScript single-page app |
| `deploy/` | Scripts that create and remove the AWS resources |
| `artifacts/` | The trained model's test report and sample photos, read by the app |

## Results

Measured once on the 1,623 held-out test photos (1,443 good, 180 defective), with the decision threshold of 0.34 chosen beforehand on the validation set:

| Measure | Result |
| --- | --- |
| ROC AUC | 0.988 |
| Defects caught (recall) | 92.2% (166 of 180) |
| Flags that were right (precision) | 85.1% (166 of 195) |
| Photos judged correctly (accuracy) | 97.4% |

The weakest products are the circuit boards with the smallest defects: the model caught 11 of 15 defects on circuit board 4 and 12 of 15 on circuit board 1. The app shows the full per-product table. All of these numbers are in `artifacts/metrics.json`, which the notebook writes and the app reads.

## Train the model

Open the notebook in Colab, choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**. It takes about half an hour and downloads two files:

- `model.tar.gz`, the model packaged for SageMaker
- `artifacts.zip`, the test report and sample photos; unzip it into `artifacts/`

## Deploy the endpoint

In [AWS CloudShell](https://console.aws.amazon.com/cloudshell/), upload `model.tar.gz` and `deploy/deploy_endpoint.sh`, then run:

```bash
bash deploy_endpoint.sh
```

The script creates an S3 bucket, an execution role, the model, and the serverless endpoint `defect-detection` in `us-west-2`, then sends a test request. It also creates an IAM user for the web app whose only permission is `sagemaker:InvokeEndpoint` on this endpoint, and prints that user's access key once. Running the script again with a new `model.tar.gz` updates the endpoint in place.

`bash teardown.sh` removes everything the deploy script created.

## Run the app

```bash
cp .env.example .env      # add the endpoint name and the app user's access key
docker compose up --build
```

Then open http://localhost:8000. With `SAGEMAKER_ENDPOINT` left empty the app still runs and says that the model isn't connected.

For development, run the two halves separately:

```bash
cd backend && pip install -r requirements-dev.txt && flask --app app.server run --port 8000
cd frontend && npm install && npm run dev
```

## Tests

```bash
cd backend && python -m pytest
```

The backend tests replace SageMaker with a fake client, so they need no AWS account. CI also builds the frontend and the Docker image, lints the deploy scripts, and runs every cell of the training notebook on a tiny synthetic dataset to check that training, evaluation, export and packaging still work together.

## Limits of the demo

- The model only knows the 12 VisA products. A photo of anything else still gets a score, but the score means little.
- The heatmap is coarse (a 12 × 12 grid stretched over the photo). It shows roughly where the evidence was, not an outline of the defect.
- After a few idle minutes the endpoint goes cold, and the next check can take up to a minute. Opening the page wakes it in the background.
- Uploaded photos are sent to the endpoint and are not stored. Checks are rate-limited per visitor because each one has a small cost.

## Credits

Training data and sample photos: the [Visual Anomaly (VisA) dataset](https://registry.opendata.aws/visa/) by Amazon Science, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022.

## License

The code is released under the [MIT License](LICENSE). The dataset keeps its own licence, credited above.
