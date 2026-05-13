import torch
import torch.nn.functional as F

def test(model, test_loader, criterion, device):
    model.eval()
    all_logits = []
    all_preds = []
    all_labels = []
    all_probs = []
    nll_loss = 0.0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_logits.extend(outputs.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            nll_loss += criterion(outputs, labels).item()
        
    nll_loss = nll_loss / len(test_loader)

    return nll_loss, all_logits, all_probs, all_preds, all_labels