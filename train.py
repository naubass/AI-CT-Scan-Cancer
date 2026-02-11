import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import os

# Main Function
def main():
    DATA_DIR = 'dataset/train' 
    MODEL_SAVE_PATH = 'cancer_model.pth'
    BATCH_SIZE = 32
    NUM_EPOCHS = 15 
    LEARNING_RATE = 0.0001 

    # Cek folder
    if not os.path.exists(DATA_DIR):
        print(f"Error: Folder '{DATA_DIR}' tidak ditemukan!")
        return

    print("Menyiapkan data X-Ray/CT-Scan...")
    
    # Augmentasi Data Medis 
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(), 
        transforms.RandomRotation(10),     
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(DATA_DIR, data_transforms)
    class_names = train_dataset.classes
    dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"Kelas ditemukan: {class_names}")
    print(f"Total gambar: {len(train_dataset)}")

    # Setup Model & Device ResNet50
    print("Membangun model ResNet50...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    # Load ResNet50 Pretrained
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Ganti Fully Connected Layer terakhir
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    
    model = model.to(device)

    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()

    # Pakai Learning Rate kecil (1e-4) biar tidak 'lompat-lompat' saat belajar
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) 
    print("Mulai training...")
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            total += inputs.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct.double() / total

        print(f'Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}')

    # Save Model
    checkpoint = {
        'model_state': model.state_dict(),
        'class_names': class_names
    }
    torch.save(checkpoint, MODEL_SAVE_PATH)
    print(f"Model tersimpan di '{MODEL_SAVE_PATH}'")

if __name__ == '__main__':
    main()