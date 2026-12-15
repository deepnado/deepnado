# deepnado system design

These documents describe how `deepnado` works: what problem it solves, how data moves through it,
what the neural network does, and how a model is trained and judged. They are written for engineers
who are comfortable with software and basic math but are not machine-learning specialists. ML terms
are defined when they first appear and collected in the [glossary](#glossary) below.

Diagrams use [Mermaid](https://mermaid.js.org/), which GitHub and most Markdown viewers render
inline.

## Reading order

| # | Document | What it covers |
| --- | --- | --- |
| 1 | [Overview](01-overview.md) | The problem, the TorNet dataset, radar basics, and the system in context |
| 2 | [Architecture](02-architecture.md) | Components, module map, the runtime sequence of a training run, deployment |
| 3 | [Data pipeline](03-data-pipeline.md) | From `catalog.csv` to batches of tensors on a GPU, including the sample cache |
| 4 | [Model](04-model.md) | The convolutional network, CoordConv, and how a likelihood map becomes a yes/no |
| 5 | [Training and evaluation](05-training-and-evaluation.md) | Loss, optimizer, learning-rate schedule, multi-GPU training, metrics, checkpoints, honest test scores |
| 6 | [Operations](06-operations.md) | Configuration reference, running jobs, outputs, troubleshooting |
| 7 | [Design decisions and known issues](07-decisions-and-known-issues.md) | Why things are the way they are, and what is currently wrong or unfinished |
| 8 | [Results and recommendations](08-results-and-recommendations.md) | Scores and learning curves from the latest full runs, comparison with the TorNet paper, and what to change next |
| — | [Baseline report](baseline/README.md) | PDF: the single-frame model (v4, 5 seeds) against the TorNet paper's CNN, built by `scripts/baseline_report.py` |
| — | [Paper](paper/README.md) | PDF in academic format: the TorNet CNN, our single-frame reimplementation and its comparison with the paper, the space–time attention model (t7) and where and why it beats the paper, built by `scripts/temporal_paper.py` |
| — | [Temporal model design](temporal_model/README.md) | The planned multi-frame model: architectures, changes to the baseline, new hyperparameters, hardware fit, experiment plan |
| — | [Hardware](hardware/README.md) | The machines training runs on: the [test rig](hardware/test-rig.md)'s inventory, GPU power caps, thermals and memory limits |

## The system in one picture

```mermaid
flowchart LR
    subgraph Inputs
        NC[("TorNet .nc files<br/>+ catalog.csv")]
        CFG["Training config<br/>(JSON)"]
    end
    subgraph deepnado
        CACHE["deepnado-cache<br/>(optional, one-off)"]
        DATA["Data pipeline<br/>select, read, transform, batch"]
        MODEL["CNN model<br/>radar image → tornado score"]
        TRAIN["Trainer<br/>loss, optimizer, metrics"]
    end
    subgraph Outputs
        CKPT[("Checkpoints<br/>logs/…/checkpoints")]
        MLF[("MLflow server<br/>metrics, charts, images,<br/>checkpoint copies")]
    end
    NC --> CACHE --> DATA
    NC --> DATA
    CFG --> TRAIN
    DATA --> TRAIN
    MODEL <--> TRAIN
    TRAIN --> CKPT & MLF
```

## Glossary

| Term | Meaning |
| --- | --- |
| **Sample** | One radar snapshot of a small patch of sky (60° × 60 km) plus its label. The unit the model sees. |
| **Label** | The correct answer for a sample: 1 if a tornado is present, 0 otherwise. |
| **Tensor** | An n-dimensional array (like a NumPy array) that can live on a GPU. |
| **Batch** | A group of samples processed together in one step, for GPU efficiency. |
| **Epoch** | One full pass over the training set. |
| **Step** | One update of the model's weights, made after one batch. |
| **Weights / parameters** | The ~8 million numbers inside the network that training adjusts. |
| **Forward pass** | Running inputs through the network to get an output. |
| **Loss** | A single number measuring how wrong the model's outputs are on a batch. Training tries to make it small. |
| **Gradient / backpropagation** | The derivative of the loss with respect to every weight, computed automatically; tells the optimizer which way to nudge each weight. |
| **Optimizer** | The algorithm (here Adam) that turns gradients into weight updates. |
| **Learning rate (LR)** | How large each weight update is. |
| **Logit** | A raw, unbounded model score. A sigmoid or softmax turns it into a probability. |
| **Convolution (conv)** | A small filter (here 3×3) slid across an image, computing a weighted sum at each position. The basic layer of a CNN. |
| **CNN** | Convolutional neural network: a stack of convolution layers. |
| **Channel** | One "layer" of an image, like R, G or B in a photo. Here each radar variable at each elevation is a channel. |
| **Feature map** | The image-like output of a convolution layer. |
| **Pooling** | Downsampling a feature map by keeping the max (or average) in each small window. |
| **Overfitting** | Fitting the training data so closely that performance on new data gets worse. |
| **Underfitting** | Not yet having learned what the training data can teach: training and validation scores are both mediocre and close together. |
| **Train / validation / test** | Data used to fit weights / to choose between epochs or settings / to report a final, untouched score. |
| **Checkpoint** | A saved copy of the model's weights (and optimizer state) at some point in training. |
| **DDP** | Distributed Data Parallel: one copy of the model per GPU, each on a different slice of the data, gradients averaged across GPUs every step. |
| **AUC / AUCPR** | Threshold-free measures of how well the model ranks tornadoes above non-tornadoes. See [Training and evaluation](05-training-and-evaluation.md#metrics). |
