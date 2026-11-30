from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def main() -> None:
    # Load names dataset (place names.txt in the same folder or update the path)
    names_path = Path("names.txt")
    words = names_path.read_text(encoding="utf-8").splitlines()

    print(f"Total words: {len(words)}")
    print(f"Min word length: {min(len(w) for w in words)}")
    print(f"Max word length: {max(len(w) for w in words)}")

    # Build character <-> index mappings ('.' is index 0, 'a'-'z' are 1-26)
    chars = sorted(set("".join(words)))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0
    itos = {i: s for s, i in stoi.items()}

    # Count bigrams and create neural-network training examples.
    N = torch.zeros((27, 27), dtype=torch.int32)
    xs, ys = [], []
    for w in words:
        chs = ["."] + list(w) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            N[ix1, ix2] += 1
            xs.append(ix1)
            ys.append(ix2)

    xs = torch.tensor(xs)
    ys = torch.tensor(ys)

    # Train a single-layer bigram neural network. Each input character is
    # one-hot encoded, and W learns logits for every possible next character.
    generator = torch.Generator().manual_seed(2147483647)
    W = torch.randn((27, 27), generator=generator, requires_grad=True)
    xenc = F.one_hot(xs, num_classes=27).float()

    for _ in range(50):
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(dim=1, keepdim=True)
        loss = -probs[torch.arange(len(xs)), ys].log().mean()
        loss = loss + 0.01 * (W**2).mean()

        W.grad = None
        loss.backward()
        with torch.no_grad():
            W -= 50.0 * W.grad

    print(f"Final training loss: {loss.item():.4f}")

    # Generate names by repeatedly asking the trained network for the next
    # character, stopping when it predicts the special '.' end token.
    sample_generator = torch.Generator().manual_seed(2147483647)
    print("\nGenerated words:")
    with torch.no_grad():
        for _ in range(10):
            generated = []
            ix = stoi["."]

            while True:
                xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
                logits = xenc @ W
                probs = F.softmax(logits, dim=1)
                ix = torch.multinomial(
                    probs,
                    num_samples=1,
                    replacement=True,
                    generator=sample_generator,
                ).item()

                if ix == stoi["."]:
                    break
                generated.append(itos[ix])

            print("".join(generated))

    # Visualized the bigram count matrix 
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(N, cmap="Blues")

    for i in range(27):
        for j in range(27):
            chstr = itos[i] + itos[j]
            ax.text(j, i, chstr, ha="center", va="bottom", color="gray")
            ax.text(j, i, str(N[i, j].item()), ha="center", va="top", color="gray")

    ax.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

