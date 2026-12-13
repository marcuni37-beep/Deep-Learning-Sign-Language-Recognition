"""
STEP 3 - Train the small CNN from scratch (tiny / small / medium) on the images.

Written following the course exercises (Week 3 "CNN1" and Week 6 "transfer learning")
and the slides of Week 3, Week 4 and Week 6.

What happens, in order:
  1. Settings: simple variables (which network, number of epochs, batch size, learning rate...).
  2. Data: block split of the Kaggle images into train and validation (processing_common.py),
     data augmentation only for the training images, normalization (mean 0.5, std 0.5).
  3. Model (models_cnn.py), cross-entropy loss, Adam optimizer with weight decay (L2).
  4. For each epoch:
       - TRAIN: all training images, loss, backpropagation, update of the weights.
       - VALIDATION: loss and accuracy on the validation images (no weight updates).
       - EARLY STOPPING (Week 4, slide 45): if the validation loss is the best so far, the network
         is saved; if it does not improve for `patience` epochs, the training stops.
  5. Plot of the training and validation curves (loss and accuracy), saved for the report.

Regularization used (Week 4): weight decay, dropout, batch norm, data augmentation, early stopping.

How to run it: change the settings below (e.g. model_name = "tiny") and run
    python 03_train_cnn.py
The dataset must be in the folder "data" inside the project.
"""

import matplotlib.pyplot as plt


import torch
from torch import nn
from torch.utils.data import DataLoader

import processing_common as dc
from models_cnn import build_model, count_parameters

torch.manual_seed(0)    # same random numbers every time -> results can be repeated

# Get cpu or gpu device for training 
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# lists where we store loss and accuracy of every epoch 
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []


def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()                       # dropout ON, batch norm uses the batch statistics
    total_loss, correct = 0, 0          # track the total loss and the correct answers of the epoch

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)
        total_loss += loss.item()       # accumulate loss

        # Backpropagation
        loss.backward()                 # compute the gradients
        optimizer.step()                # update the weights
        optimizer.zero_grad()           # reset the gradients for the next batch

        # Calculate accuracy
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    avg_loss = total_loss / len(dataloader)     # average loss of the epoch
    avg_accuracy = correct / size               # accuracy of the epoch

    train_losses.append(avg_loss)               # store the average loss of the epoch
    train_accuracies.append(avg_accuracy)       # store the accuracy of the epoch

    print(f"Train loss: {avg_loss:>7f}, Accuracy: {(100*avg_accuracy):>0.1f}%")


def val(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()                        # dropout OFF, batch norm uses the saved statistics
    val_loss, correct = 0, 0
    with torch.no_grad():               # no gradients: we only measure, we do not train
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            val_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    val_loss /= num_batches
    correct /= size

    val_losses.append(val_loss)         # store the validation loss of the epoch
    val_accuracies.append(correct)      # store the validation accuracy of the epoch

    print(f"Validation: \n Avg loss: {val_loss:>8f}, Accuracy: {(100*correct):>0.1f}% \n")

data_dir = "data/asl_alphabet_train/asl_alphabet_train"
model_name = "small"      # which network: "tiny", "small" or "medium"
num_epochs = 40           # maximum number of epochs: early stopping usually stops before
batch_size = 64           # number of images in each batch
learning_rate = 1e-3      # step size of the optimizer
patience = 5              # early stopping: stop after 5 epochs without improvement of the validation loss
augment = True            # True = train with data augmentation, False = without (experiment)

# name of the file where we save the best network, e.g. best_small.pt or best_small_noaug.pt
# (a different name for each experiment, so one training does not overwrite another)
checkpoint_file = "best_" + model_name + ".pt"
curves_file = "curves_" + model_name + ".png"
if augment == False:
    checkpoint_file = "best_" + model_name + "_noaug.pt"
    curves_file = "curves_" + model_name + "_noaug.png"

#----DATA-----
# Data augmentation and normalization for training
# Just normalization for validation
data_transforms = {
    'train': dc.train_transform, #augmentation + normalization
    'val': dc.val_transform, #only normalization
}
if augment == False:                          # experiment without data augmentation
    data_transforms['train'] = dc.val_transform

# Create training and validation datasets
# (instead of ImageFolder we use the block split, so that train and validation are not neighbouring frames)
train_paths, train_labels = dc.block_split(data_dir, 'train')
val_paths, val_labels = dc.block_split(data_dir, 'val') #split a blocchi con le liste dei percorsi per le immagini e le lettere
image_datasets = {
    'train': dc.ImageDataset(train_paths, train_labels, transform=data_transforms['train']),
    'val': dc.ImageDataset(val_paths, val_labels, transform=data_transforms['val']),
}

# Create training and validation dataloaders
dataloaders_dict = {x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True) for x in ['train', 'val']}


# ---------------- Check some of the properties of the data set  ----------------
classes = dc.CLASSES
print(classes)

num_training_samples = len(image_datasets['train'])
print(f"Number of samples in the training data: {num_training_samples}")

num_val_samples = len(image_datasets['val'])
print(f"Number of samples in the validation data: {num_val_samples}")

for X, y in dataloaders_dict['train']:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")

    fig, axes = plt.subplots(1, 6, figsize=(10, 10))
    axes = axes.flatten()

    for i in range(6):
        img = X[i] * 0.5 + 0.5                 # undo the normalization (-1..1 -> 0..1) to show the image
        axes[i].imshow(img.permute(1, 2, 0))   # (channels, rows, columns) -> (rows, columns, channels)
        axes[i].set_title(f"Label: {classes[y[i]]}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

    break

   # ---------------- Model, loss function, optimizer ----------------
# Define model (models_cnn.py) and send it to the device 
model = build_model(model_name, len(classes), dropout=0.3).to(device)
print(model)

n_params = count_parameters(model)
print(f"Number of parameters of the model {model_name}: {n_params}")

# Defining a loss function: classification cross-entropy 
loss_fn = nn.CrossEntropyLoss()

# Adam optimizer with L2 regularization (weight_decay)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)


# ---------------- Training with early stopping ----------------
best_val_loss = float("inf")       # best validation loss so far ("infinite" at the start, so the first epoch is always better)
epochs_without_improvement = 0     # how many epochs in a row without improvement

for t in range(num_epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(dataloaders_dict['train'], model, loss_fn, optimizer)
    val(dataloaders_dict['val'], model, loss_fn)

    # Early stopping: save the weights if the validation loss is the best so far
    if val_losses[-1] < best_val_loss: #se la val loss di questa epoca è piu bassa della migliore
        best_val_loss = val_losses[-1] #lo aggiorno
        epochs_without_improvement = 0 #azzera se c'è stato un miglioramento
        torch.save({ #salva la rete
            "model_name": model_name,           # to rebuild the same network later (04_predict_cnn.py)
            "state_dict": model.state_dict(),   # the learned weights
            "classes": classes,                 # the list of the classes
            "img_size": dc.IMG_SIZE,            # size of the images (64)
            "dropout": 0.3,
        }, checkpoint_file)
        print("Validation loss improved: model saved\n")
    else:
        epochs_without_improvement += 1
        print(f"No improvement for {epochs_without_improvement} epoch(s)\n")

    # stop if the validation loss has not improved for 'patience' epochs
    if epochs_without_improvement >= patience: #se il contatore raggiunge il massimo significa che non sta piu migliorando
        print("Early stopping: the validation loss is not improving anymore")
        break

print("Done!")

# ---------------- Training and validation curves  ----------------
epochs_done = len(train_losses)    # epochs actually done (early stopping can stop before num_epochs)

plt.figure(figsize=(8, 8))

plt.subplot(2, 1, 1)
plt.plot(range(1, epochs_done + 1), train_losses, label="Train Loss")
plt.plot(range(1, epochs_done + 1), val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Validation Loss over Epochs")
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(range(1, epochs_done + 1), train_accuracies, label="Train Accuracy")
plt.plot(range(1, epochs_done + 1), val_accuracies, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy over Epochs")
plt.legend()

plt.tight_layout()
plt.savefig(curves_file)           # save the figure for the report
plt.show()


# ---------------- Best epoch ----------------
best_epoch = val_losses.index(min(val_losses)) + 1     # epoch with the lowest validation loss
print(f"Best epoch: {best_epoch}")
print(f"Validation loss: {val_losses[best_epoch - 1]:.4f}, Validation accuracy: {100 * val_accuracies[best_epoch - 1]:.1f}%")
print(f"Model saved in {checkpoint_file}, figure saved in {curves_file}")