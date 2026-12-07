
import torch
import torch.nn.functional as F


def svhn_loss(length_logits, digit_logits, lengths, digits,
              pad_label=-100):

    length_loss = F.cross_entropy(
        length_logits,
        lengths - 1
    )

    digit_loss = F.cross_entropy(
        digit_logits.reshape(-1, 10),
        digits.reshape(-1),
        ignore_index=pad_label
    )

    total_loss = length_loss + digit_loss

    return total_loss, length_loss, digit_loss


@torch.no_grad()
def evaluate_svhn(model, data_loader, device):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    correct_lengths = 0
    correct_digits = 0
    total_digits = 0
    correct_sequences = 0

    digit_correct = torch.zeros(10, dtype=torch.long)
    digit_total = torch.zeros(10, dtype=torch.long)

    for batch in data_loader:

        images = batch["image"].to(device)
        lengths = batch["length"].to(device)
        digits = batch["digits"].to(device)

        length_logits, digit_logits = model(images)

        loss, _, _ = svhn_loss(
            length_logits, digit_logits, lengths, digits
        )

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predicted_lengths = length_logits.argmax(dim=1) + 1
        predicted_digits = digit_logits.argmax(dim=2)

        correct_lengths += (
            predicted_lengths == lengths
        ).sum().item()

        valid_mask = digits != -100
        digit_matches = predicted_digits == digits

        correct_digits += (
            digit_matches & valid_mask
        ).sum().item()

        total_digits += valid_mask.sum().item()

        sequence_matches = (
            (predicted_lengths == lengths)
            & (digit_matches | ~valid_mask).all(dim=1)
        )

        correct_sequences += sequence_matches.sum().item()

        for digit in range(10):

            mask = digits == digit

            digit_total[digit] += mask.sum().cpu()

            digit_correct[digit] += (
                (predicted_digits == digit) & mask
            ).sum().cpu()

    per_digit_recall = {
        digit: (
            100.0 * digit_correct[digit].item()
            / digit_total[digit].item()
            if digit_total[digit].item() > 0
            else 0.0
        )
        for digit in range(10)
    }

    return {
        "loss": total_loss / total_samples,
        "length_accuracy": 100.0 * correct_lengths / total_samples,
        "digit_accuracy": 100.0 * correct_digits / total_digits,
        "sequence_accuracy": 100.0 * correct_sequences / total_samples,
        "per_digit_recall": per_digit_recall
    }
