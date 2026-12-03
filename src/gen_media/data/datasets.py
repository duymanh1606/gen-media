from torchvision import datasets, transforms

def cifar10(root):
    tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])
    return datasets.CIFAR10(root, train=True, download=True, transform=tf)