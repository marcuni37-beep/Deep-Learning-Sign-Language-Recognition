import re #to find the number in the file name (frame_number)
from pathlib import Path #to work with folders and file paths (the same on Windows and Mac)

import numpy as np
from PIL import Image, ImageOps #to read and use the images

from torch.utils.data import Dataset
from torchvision import transforms #to transform our images in Pytorch

#we have to try different image size to find the best that makes the CNN faster but still be able to recognize the hand
IMG_SIZE = 64   # images are 200x200; 64x64 keeps the small CNN fast. Try 96 too if there is time.

#we have 29 classes, we have to delete J and Z because are dynamic --> 27 calsses (24 for the letter and SPACE, DELETE and NOTHING)
#now we convert the letters into numbers
CLASSES = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"] + ["del", "nothing", "space"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

#now we transform the images into numpyarray
def preprocess(path, img_size=IMG_SIZE):
    img = Image.open(path) #we obtain the PIL image
    img = ImageOps.exif_transpose(img).convert("RGB") #ATTENZIONE:phone photos are often saved sideways with a hidden EXIF note "rotate me": exif_transpose applies it (if there is no note, it does nothing)
    #for our photos we have to cut the image to obtain a square and then obtain the same dimension 64x64
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((img_size, img_size), Image.BILINEAR) #mean of the closest pixel, to obtain a smallest image with correct pixels
    return np.array(img) #return the image as a numpy array (row, column, channel)

to_tensor = transforms.ToTensor()

#-------------------------------------------------
#we normalize the pixels
SIMPLE_MEAN = [0.5, 0.5, 0.5]
SIMPLE_STD = [0.5, 0.5, 0.5]
# PRE-TRAINED ResNet18: use the numbers it was trained with (ImageNet) -->  QUESTO PER EMMA, A ME NON SERVE
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

#-------------------------------------------------
#we try to do data augumentation randomly, because Kaggle photos are very similar and with the same people, wherease our photos are new people in new environment so we change each training photo just to variety

#per la small CNN
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),#we move the hand a bit
    transforms.RandomRotation(10),#we rotate the hand +-10 degree, not more because some orientation is used to distinguish some letters
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),#we change a bit brightness and colourse and contrast
    transforms.Normalize(SIMPLE_MEAN, SIMPLE_STD),
])
val_transform = transforms.Compose([
    transforms.Normalize(SIMPLE_MEAN, SIMPLE_STD),
])

#per la ResNet18, quindi solo per EMMA
RESNET_IMG_SIZE = 224
resnet_train_transform = transforms.Compose([
    transforms.RandomResizedCrop(RESNET_IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
resnet_val_transform = transforms.Compose([
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

#ATTENZIONE: se decidiamo di fare le foto nostre tutte con la mano destra ok, se invece alcune le facciamo con la sinistra allora è meglio che aggiungiamo anche una riga per fare un horizontal flip, cosi che specchiamo alcune foto nel training e il modello riesce a riconoscere anche la mano specchiata (che in alcuni casi corrisponde a una mano mancina che fa l'alfabeto)

#-------------------------------------
#dataset
class ImageDataset(Dataset):
    def __init__(self, paths, labels, img_size=IMG_SIZE, transform=None, cache=True):
        self.paths = list(paths)
        self.labels = list(labels)
        self.classes = CLASSES
        self.img_size = img_size
        self.transform = transform
        self.cache = None
        if cache: #we do this here so we have our images already ready (wihtout data augmentation)
            print(f"  loading {len(self.paths)} images into memory...")
            self.cache = np.stack([preprocess(p, img_size) for p in self.paths])

    def get_raw(self, i): #with the cache the image is already ready; without the cache (our photos) we prepare it now
        return self.cache[i] if self.cache is not None else preprocess(self.paths[i], self.img_size)

    def __len__(self): #how many images we have
        return len(self.paths)

    def __getitem__(self, i): #data augmentation is done here, not in the cache, so the same image is seen differently each epoch
        x = to_tensor(self.get_raw(i))
        if self.transform is not None:
            x = self.transform(x)
        y = CLASS_TO_IDX[self.labels[i]]
        return x, y

#--------------------------
# The images of each letter are consecutive FRAMES of a video: neighbouring images are almost
# identical. So we do NOT split at random (a frame in train and the next one in validation would
# make validation too easy). We make a BLOCK split, for each letter:
#   - sort the frames in time order (A1, A2, ... A3000)
#   - first 85% of the frames  -> TRAIN
#   - next 30 frames           -> thrown away (GAP, so train and validation are not neighbours)
#   - the rest                 -> VALIDATION
#   - keep only 1 frame every 3 (neighbours are near-copies anyway; 3x faster)
# The MediaPipe script (01/02) uses this SAME function, so MLP/GNN have exactly the same split. --> questo non lo so perchè il codice del mio amico che fa MLP e GNN non so come viene fatto

def frame_number(path):#this function transform A123.jpg in 123 to sort them in time order (and not like A1, A10, A100... A2, A20...)
    numbers = re.findall(r"\d+", path.stem)   #re is a library that finds pieces of text that follows a schema
    return int(numbers[-1]) if numbers else -1

def block_split(data_dir, split, every=3, val_fraction=0.15, gap=30):
    """Paths and letters of the 'train' (or 'val') images of the Kaggle folder data_dir
    (one sub-folder per letter: A/, B/, ...). J and Z are not in CLASSES, so they are skipped."""
    paths, labels = [], []
    for letter in CLASSES:
        images = sorted(Path(data_dir, letter).glob("*.jpg"), key=frame_number)
        val_start = int(len(images) * (1 - val_fraction)) #where the validation start (3000*0,85=2550)
        for i, img in enumerate(images):
            if i < val_start:
                this_split = "train"
            elif i < val_start + gap:
                continue                     #gap: not used
            else:
                this_split = "val"
            if i % every != 0:
                continue                     #keep 1 frame every 3
            if this_split == split:
                paths.append(str(img))
                labels.append(letter)
    return paths, labels

def load_photo_folder(folder, img_size=IMG_SIZE, transform=None, cache=False):
    #Dataset from OUR photos (the test set): a folder with one sub-folder per letter (A/, B/, C/, ...). The folder must contain ONLY these sub-folders, and they must contain ONLY photos (JPG or PNG).
    paths, labels = [], []
    for sub in sorted(Path(folder).iterdir()):      #each sub-folder = one letter
        for p in sorted(sub.iterdir()):             #each photo of that letter
            paths.append(str(p))
            labels.append(sub.name)                 #the letter is the name of the sub-folder
    return ImageDataset(paths, labels, img_size, transform, cache)
