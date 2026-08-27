from torch.utils.data import Dataset
import numpy as np
import torch


class Non_iid(Dataset):
    def __init__(self, x, y):
        x_tensor = torch.as_tensor(x)
        if x_tensor.ndim == 3:
            x_tensor = x_tensor.unsqueeze(1)
        elif x_tensor.ndim == 4 and x_tensor.shape[1] not in (1, 3) and x_tensor.shape[-1] in (1, 3):
            x_tensor = x_tensor.permute(0, 3, 1, 2)

        self.x_data = x_tensor.to(torch.float32)
        self.y_data = torch.as_tensor(y, dtype=torch.int64)
        self.cuda_available = torch.cuda.is_available()

    #Return the number of data
    def __len__(self):
        return len(self.x_data)

    #Sampling
    def __getitem__(self, idx):
        x = self.x_data[idx]
        y = self.y_data[idx]

        if self.cuda_available:
            return x.cuda(), y.cuda()
        else:
            return x, y


class NonIidSubset(Dataset):
    """Dataset subset that keeps labels available for client statistics.

    Unlike ``Non_iid``, this wrapper delegates samples back to the source
    torchvision dataset so dataset-specific transforms (for example TinyImageNet
    resizing and normalization) are preserved after the non-IID partition.
    """

    def __init__(self, dataset, indices, targets):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.y_data = torch.as_tensor(np.asarray(targets)[self.indices], dtype=torch.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[int(self.indices[idx])]


def data_stats(non_iid_datasets, num_classes, num_clients):

    client_data_counts = {client:{} for client in range(num_clients)}
    client_total_samples = []
    for client, data in enumerate(non_iid_datasets):
        total_sample = 0
        y_np = data.y_data.cpu().numpy()
        for label in range(num_classes):
            idx_label = len(np.where(y_np == label)[0])
            # client_data_counts[client].append(idx_label/data.__len__() * 100)
            label_sum = np.sum(idx_label)
            client_data_counts[client][label] = label_sum
            total_sample += label_sum
        client_total_samples.append(total_sample)

    return client_data_counts, client_total_samples


def Non_iid_split(num_classes, num_clients, tr_datasets, te_datasets, alpha):
    """
    Input: num_classes, num_clients, datasets, alpha
    Output: Dataset classes of the number of num_clients
    """
    tr_idx_batch = [[] for _ in range(num_clients)]
    tr_data_index_map = {}
    te_idx_batch = [[] for _ in range(num_clients)]
    te_data_index_map = {}

    tr_targets = np.asarray(tr_datasets.targets)
    te_targets = np.asarray(te_datasets.targets)

    #for each calss in the training/test dataset
    for label in range(num_classes):
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients)) #It generates dirichichlet random variable with alpha over num_clients

        tr_idx_label = np.where(tr_targets == label)[0] #np.where returns corresponding indices and datatype
        np.random.shuffle(tr_idx_label)
        tr_proportions = (np.cumsum(proportions) * len(tr_idx_label)).astype(int)[:-1]

        tr_idx_batch = [idx_j + idx.tolist() for idx_j, idx in
                         zip(tr_idx_batch, np.split(tr_idx_label, tr_proportions))]

        te_idx_label = np.where(te_targets == label)[0]
        np.random.shuffle(te_idx_label)
        te_proportions = (np.cumsum(proportions) * len(te_idx_label)).astype(int)[:-1]

        te_idx_batch = [idx_j + idx.tolist() for idx_j, idx in
                         zip(te_idx_batch, np.split(te_idx_label, te_proportions))]

    for client in range(num_clients):
        np.random.shuffle(tr_idx_batch[client])
        tr_data_index_map[client] = tr_idx_batch[client]
        te_data_index_map[client] = te_idx_batch[client]

    Non_iid_tr_datasets = []
    Non_iid_te_datasets = []

    for client in range(num_clients):
        Non_iid_tr_datasets.append(NonIidSubset(tr_datasets, tr_data_index_map[client], tr_targets))
        Non_iid_te_datasets.append(NonIidSubset(te_datasets, te_data_index_map[client], te_targets))

    return Non_iid_tr_datasets, Non_iid_te_datasets
