# Sequence-to-Sequence Learning with Transformers for Arithmetic

This project implements an Encoder-Decoder Transformer model for solving basic arithmetic operations (addition and subtraction). The model processes character sequences like "123+45" and generates solutions like "168".

## Project Structure

```
arithmetic-transformer/
├── create_dataset.py        # Data generation script
├── transformer_model.py     # Transformer architecture implementation
├── train.py                 # Training and evaluation code
├── analyze.py               # Error analysis and visualization 
├── simple_analyze.py        # Simplified analysis functionality
├── main.py                  # Main entry point script
├── ablation_study.py        # Script for ablation studies
├── train_variations.py      # Script to train model variations
├── checkpoints/             # Model checkpoints
├── results/                 # Results and analysis
│   ├── analysis/            # Analysis results and visualizations
│   └── test_predictions.csv # Test set predictions
└── README.md                # This file
```

## Environment Setup

### Requirements

- Python 3.7+
- PyTorch 1.7+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

### Installation

1. Clone the repository:
```bash
git clone https://github.com/varunmistry11/arithmetic-transformer.git
cd arithmetic-transformer
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

3. Install the required packages:
```bash
pip install torch pandas numpy matplotlib seaborn scikit-learn
```

## Running the Code

### 1. Data Generation

Generate the arithmetic datasets:

```bash
python create_dataset.py
```

This will create:
- `arithmetic_train.csv` - Training set with ~80,000 examples
- `arithmetic_val.csv` - Validation set with ~10,000 examples
- `arithmetic_test.csv` - Test set with ~10,000 examples (including generalization problems)

### 2. Training the Model

Train the base Transformer model:

```bash
python main.py --mode train
```

Optional parameters:
- `--d_model <int>`: Embedding dimension (default: 256)
- `--num_heads <int>`: Number of attention heads (default: 8)
- `--num_encoder_layers <int>`: Number of encoder layers (default: 4)
- `--num_decoder_layers <int>`: Number of decoder layers (default: 4)
- `--d_ff <int>`: Feed-forward dimension (default: 1024)
- `--dropout <float>`: Dropout rate (default: 0.1)
- `--batch_size <int>`: Batch size (default: 128)
- `--epochs <int>`: Number of training epochs (default: 20)

The training script will save model checkpoints to the `checkpoints/` directory.

### 3. Testing the Model

Evaluate the model on the test set:

```bash
python main.py --mode test
```

This will:
- Load the best model from training
- Evaluate on the test set
- Save predictions to `results/test_predictions.csv`
- Output metrics (loss, exact match accuracy, token accuracy, perplexity)

### 4. Analyzing Results

Run the analysis script to visualize and analyze model performance:

```bash
python main.py --mode analyze
```

This will:
- Generate error analysis
- Create visualizations of model performance
- Save analysis results to `results/analysis/`

### 5. Ablation Studies

Run ablation studies to compare different model configurations:

```bash
python ablation_study.py
```

This evaluates model variations like different embedding dimensions and layer counts.

Alternatively, to train multiple model variations:

```bash
python train_variations.py
```

### 6. Complete Pipeline

To run the entire pipeline (data generation, training, testing, and analysis):

```bash
python main.py --mode all
```

## Implementation Details

### Transformer Architecture

The implementation follows the standard Transformer architecture from "Attention Is All You Need":
- Multi-head attention mechanisms
- Position-wise feed-forward networks
- Layer normalization and residual connections
- Encoder-decoder structure with cross-attention

### Data Processing

- Input: Character-level tokenization of arithmetic expressions
- Output: Character-level tokenization of numeric solutions
- Special tokens: PAD, UNK, SOS, EOS

### Training Configuration

- Loss function: Cross-entropy loss (ignoring padding tokens)
- Optimizer: Adam (β₁=0.9, β₂=0.98, ε=1e-9)
- Learning rate: 0.0001
- Metrics: Exact match accuracy, token accuracy, perplexity

## Results and Analysis

After training, various analysis results can be found in the `results/analysis/` directory:
- Error distribution plots
- Accuracy by problem length
- Accuracy by operation type
- Analysis of carrying/borrowing errors
- Ablation study comparisons

