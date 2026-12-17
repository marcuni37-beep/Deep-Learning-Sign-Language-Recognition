"""
STEP 3 (ResNet) - Transfer learning: train a ResNet18 pre-trained on ImageNet to recognise our letters.

Written following the course: Week 6 "Transfer learning" (slides 24-30 and the exercise with ants and bees)
and the Week 3 exercise "CNN1" (train / validation functions, curves).

What happens, in order:
  1. Settings: simple variables (number of epochs, batch size, learning rate...).
  2. Data: the SAME block split of the small CNN (processing_common.py), but images of 224x224
     (the size ResNet18 was trained with) and the ImageNet normalization.
     Data augmentation only for the training images (the same as the small CNN).
  3. Model (models_cnn.py): ResNet18 pre-trained on ImageNet, all layers frozen,
     the last layer (fc) replaced with a new one with our 27 classes ("feature extraction", slide 24).
     Optional: also the last block (layer4) is trained ("fine tuning", slide 26).
  4. Only the parameters that are not frozen are given to the optimizer (SGD with momentum, slide 29).
  5. For each epoch: TRAIN, VALIDATION, EARLY STOPPING (Week 4, slide 45): the best network is saved.
  6. Plot of the training and validation curves (loss and accuracy), saved for the report.

How to run it: change the settings below and run
    python 03_train_resnet.py
The dataset must be in the folder "data" inside the project.
The first time, the pre-trained weights of ResNet18 are downloaded from the internet (about 45 MB).
"""

import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

import processing_common as dc
from models_cnn import build_model, count_parameters

torch.manual_seed(0)    # same random numbers every time -> results can be repeated

# GPU on Colab (cuda), Apple chip on a Mac (mps), otherwise CPU
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
     device = "mps"
else:
     device = "cpu"


# lists where we store loss and accuracy of every epoch (as in the Week 3 exercise)
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []


def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()                       # training mode
    total_loss, correct = 0, 0          # track the total loss and the correct answers of the epoch

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)
        total_loss += loss.item()       # accumulate loss

        # Backpropagation
        loss.backward()                 # compute the gradients (only for the layers that are not frozen)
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
    model.eval()                        # evaluation mode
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


# ---------------- Settings (as in the Week 6 exercise: simple variables at the top) ----------------
data_dir = "/Users/emmaborchini/Downloads/asl_dataset"  # the dataset in the folder "data" of the project
model_name = "resnet18"
num_epochs = 30           # maximum number of epochs (as in the Week 6 exercise): early stopping can stop before
batch_size = 32           # number of images in each batch (images are bigger than for the small CNN)
learning_rate = 0.0001     # as in Week 6, slide 29 (use 0.0001 if fine_tune = True)
weight_decay = 1e-4
momentum = 0.9            # as in Week 6, slide 29
patience = 5              # early stopping: stop after 3 epochs without improvement of the validation loss
augment = True            # True = train with data augmentation, False = without (experiment)
fine_tune = True         # False = train only the last layer (fc); True = train also the last block (layer4)
frames_every = 1          # keep 1 frame every 3 (as the small CNN). Use 9 to have 3 times fewer images (faster)

# names of the files where we save the best network and the curves, e.g. best_resnet18.pt
experiment = model_name
if fine_tune == True:
    experiment = experiment + "_finetune"
if augment == False:
    experiment = experiment + "_noaug"
experiment = experiment + "_v2"     # NEW: layer3 + layer4, lr 0.001 with StepLR, all images, new augmentation
checkpoint_file = "best_" + experiment + ".pt"
curves_file = "curves_" + experiment + ".png" #solo per salvare il nome in base a se c'è fine tuning o augmentation

# ---------------- Data  ----------------
# Data augmentation and normalization for training
# Just normalization for validation
# (224x224 images and ImageNet normalization: the numbers ResNet18 was trained with)
data_transforms = {
    'train': dc.resnet_train_transform,
    'val': dc.resnet_val_transform,
}
if augment == False:                          # experiment without data augmentation
    data_transforms['train'] = dc.resnet_val_transform

# Create training and validation datasets
# (the same split by person of the small CNN: persons 1-6 train, 7-8 validation;
#  the test persons 9-10 are NOT used here)
train_paths, train_labels = dc.person_split(data_dir, 'train')
val_paths, val_labels = dc.person_split(data_dir, 'val')
# keep 1 training image every 'frames_every' (faster); validation uses all the images, as the small CNN
train_paths = train_paths[::frames_every]
train_labels = train_labels[::frames_every]
# cache=False: the images are opened during training and not kept in memory
# (at 224x224 all the images in memory would need a few GB of RAM)
image_datasets = {
    'train': dc.ImageDataset(train_paths, train_labels, img_size=dc.RESNET_IMG_SIZE,
                             transform=data_transforms['train'], cache=False),
    'val': dc.ImageDataset(val_paths, val_labels, img_size=dc.RESNET_IMG_SIZE,
                           transform=data_transforms['val'], cache=False),
}

# Create training and validation dataloaders
dataloaders_dict = {x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=0) for x in ['train', 'val']}


# ---------------- Check some of the properties of the data set  ----------------
classes = dc.CLASSES
print(classes)

num_training_samples = len(image_datasets['train'])
print(f"Number of samples in the training data: {num_training_samples}")

num_val_samples = len(image_datasets['val'])
print(f"Number of samples in the validation data: {num_val_samples}")

mean = torch.tensor(dc.IMAGENET_MEAN).view(3, 1, 1)   # to undo the ImageNet normalization and show the images
std = torch.tensor(dc.IMAGENET_STD).view(3, 1, 1)

for X, y in dataloaders_dict['train']:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")

    fig, axes = plt.subplots(1, 6, figsize=(10, 10))
    axes = axes.flatten()

    for i in range(6):
        img = (X[i] * std + mean).clamp(0, 1)  # undo the normalization to show the image (values 0..1)
        axes[i].imshow(img.permute(1, 2, 0))   # (channels, rows, columns) -> (rows, columns, channels)
        axes[i].set_title(f"Label: {classes[y[i]]}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

    break


# ---------------- Model  ----------------
# load ResNet18 pre-trained on ImageNet, freeze all the layers, new last layer fc (models_cnn.py)
model_ft = build_model(model_name, len(classes))

# fine tuning : train also the last block of the network (layer4)
if fine_tune == True:
    for param in model_ft.layer3.parameters():
        param.requires_grad = True
    for param in model_ft.layer4.parameters():
        param.requires_grad = True

# Send the model to the device
model_ft = model_ft.to(device)

print(f"Total number of parameters: {count_parameters(model_ft)}")
print(f"Number of parameters that are trained: {count_parameters(model_ft, only_trainable=True)}")

# find parameters to update : only the ones that are not frozen
params_to_update = []
print("Params to learn:")
for name, param in model_ft.named_parameters():
    if param.requires_grad == True:
        params_to_update.append(param)
        print("\t", name)


# ---------------- Loss function and optimizer ----------------
# Defining a loss function: classification cross-entropy 
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)  # label smoothing to reduce overfitting (Week 6, slide 29)

# SGD with momentum, only for the parameters that are not frozen 
optimizer_ft = optim.SGD(params_to_update, lr=learning_rate, momentum=momentum, weight_decay=weight_decay)

# Decay LR by a factor of 0.1 every 7 epochs 
exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
# ---------------- Training with early stopping ----------------
best_val_loss = float("inf")       # best validation loss so far ("infinite" at the start, so the first epoch is always better)
epochs_without_improvement = 0     # how many epochs in a row without improvement

for t in range(num_epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(dataloaders_dict['train'], model_ft, loss_fn, optimizer_ft)
    val(dataloaders_dict['val'], model_ft, loss_fn)
    exp_lr_scheduler.step()

    # Early stopping : save the weights if the validation loss is the best so far
    if val_losses[-1] < best_val_loss:
        best_val_loss = val_losses[-1]
        epochs_without_improvement = 0
        torch.save({
            "model_name": model_name,              # to rebuild the same network later (04_predict_cnn.py)
            "state_dict": model_ft.state_dict(),   # the learned weights
            "classes": classes,                    # the list of the classes
            "img_size": dc.RESNET_IMG_SIZE,        # size of the images (224)
        }, checkpoint_file)
        print("Validation loss improved: model saved\n")
    else:
        epochs_without_improvement += 1
        print(f"No improvement for {epochs_without_improvement} epoch(s)\n")

    # stop if the validation loss has not improved for 'patience' epochs
    if epochs_without_improvement >= patience:
        print("Early stopping: the validation loss is not improving anymore")
        break

print("Done!")


# ---------------- Training and validation curves (as in the Week 3 exercise) ----------------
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
