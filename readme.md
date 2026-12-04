# Makemore Bigram

A PyTorch implementation of a character-level bigram language model inspired by Andrej Karpathy's *makemore*. It trains a single-layer neural network on a list of names, samples new words from the learned distribution, and plots the dataset's bigram count matrix.

## Project Structure

- `makemore.py` — Dataset loading, bigram counting, neural network training, word generation, and visualization.
- `names.txt` — Training dataset of names (one word per line, UTF-8 encoded).

## Requirements

- Python 3
- [PyTorch](https://pytorch.org/) (`torch`)
- [Matplotlib](https://matplotlib.org/) (`matplotlib`)

Install dependencies with:

```bash
pip install torch matplotlib
```

## Usage

Run the script from the project root (where `names.txt` is located):

```bash
python makemore.py
```

## How It Works

1. **Dataset Loading & Vocabulary**
   Reads `names.txt`, prints the total word count along with minimum and maximum word lengths, and builds `stoi` / `itos` character mappings with `.` at index `0` (start/end token) and the sorted characters from the dataset at indices `1`–`26`.

2. **Bigram Counting & Training Pairs**
   Pads each word with `.` at the start and end, counts all character bigrams into a `27 × 27` tensor `N`, and collects `(xs, ys)` input/target index pairs.

3. **Single-Layer Neural Network Training**
   - One-hot encodes `xs` into 27-dimensional float vectors.
   - Learns a `27 × 27` weight matrix `W` (initialized with seed `2147483647`) over 50 gradient descent steps with learning rate `50.0`.
   - Minimizes negative log-likelihood loss plus an L2 regularization term (`0.01 * (W**2).mean()`), then prints the final training loss.

4. **Sampling**
   Generates 10 words by sampling character-by-character from `F.softmax(logits, dim=1)` via `torch.multinomial` (seed `2147483647`) until the `.` end token is sampled.

5. **Visualization**
   Displays a `27 × 27` `matplotlib` heatmap of the bigram counts `N`, labeled with each character pair and its frequency.
