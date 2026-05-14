import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import scipy.io as scio

from .base import TrainBase
from model.hash_model import DSPH as HashModel
from model.optimization import BertAdam
from dataset.dataloader import dataloader
from utils import get_args
from utils.calc_utils import calc_map_k_matrix as calc_map_k
from utils.utils import HyP, build_cooccur_from_train_labels


class Trainer(TrainBase):


    def __init__(self, rank: int = 0):
        args = get_args()
        super().__init__(args, rank)
        self.logger.info(f"dataset len: {len(self.train_loader.dataset)}")


    def _refresh_label_graph_from_train(self):

        G = build_cooccur_from_train_labels(self.train_labels).to(self.rank)
        if hasattr(self, "hyp") and self.hyp is not None:
            self.hyp.label_graph = G
        else:
            self._pending_label_graph = G


    def _init_model(self):
        self.logger.info("Initializing model (ViT + Text Transformer backbone).")

        self.model = HashModel(
            outputDim=self.args.output_dim,
            clipPath=self.args.clip_path,
            writer=self.writer,
            logger=self.logger,
            is_train=self.args.is_train,
        ).to(self.rank)

        if self.args.pretrained and os.path.exists(self.args.pretrained):
            self.logger.info(f"Loading pretrained weights from {self.args.pretrained}.")
            self.model.load_state_dict(
                torch.load(self.args.pretrained, map_location=f"cuda:{self.rank}")
            )
        self.model.float()

        self.optimizer = BertAdam(
            [
                {"params": self.model.clip.parameters(),       "lr": self.args.clip_lr},
                {"params": self.model.image_hash.parameters(), "lr": self.args.lr},
                {"params": self.model.text_hash.parameters(),  "lr": self.args.lr},
            ],
            lr=self.args.lr,
            warmup=self.args.warmup_proportion,
            schedule="warmup_cosine",
            b1=0.9, b2=0.98, e=1e-6,
            t_total=len(self.train_loader) * self.args.epochs,
            weight_decay=self.args.weight_decay,
            max_grad_norm=1.0,
        )

        # SARA loss head.
        self.hyp = HyP().to(self.rank)
        if hasattr(self, "_pending_label_graph"):
            self.hyp.label_graph = self._pending_label_graph.to(self.rank)

        self.optimizer_loss = torch.optim.SGD(
            params=self.hyp.parameters(),
            lr=0.02, momentum=0.9, weight_decay=5e-4,
        )

        self.total_time = 0.0


    def _init_dataset(self):
        self.logger.info(f"Initializing {self.args.dataset} dataset.")

        self.args.index_file   = os.path.join("./dataset", self.args.dataset, self.args.index_file)
        self.args.caption_file = os.path.join("./dataset", self.args.dataset, self.args.caption_file)
        self.args.label_file   = os.path.join("./dataset", self.args.dataset, self.args.label_file)

        train_data, query_data, retrieval_data = dataloader(
            captionFile=self.args.caption_file,
            indexFile=self.args.index_file,
            labelFile=self.args.label_file,
            maxWords=self.args.max_words,
            imageResolution=self.args.resolution,
            query_num=self.args.query_num,
            train_num=self.args.train_num,
            seed=self.args.seed,
        )

        self.train_labels     = train_data.get_all_label().to(self.rank)
        self.query_labels     = query_data.get_all_label()
        self.retrieval_labels = retrieval_data.get_all_label()


        self._refresh_label_graph_from_train()

        self.args.retrieval_num = len(self.retrieval_labels)
        self.logger.info(f"query shape:     {self.query_labels.shape}")
        self.logger.info(f"retrieval shape: {self.retrieval_labels.shape}")

        loader_kwargs = dict(
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=True,
            shuffle=True,
        )
        self.train_loader     = DataLoader(dataset=train_data,     **loader_kwargs)
        self.query_loader     = DataLoader(dataset=query_data,     **loader_kwargs)
        self.retrieval_loader = DataLoader(dataset=retrieval_data, **loader_kwargs)


    def train_epoch(self, epoch: int):
        self.change_state(mode="train")
        self.logger.info(f">>>>>> epoch: {epoch}/{self.args.epochs}")

        all_loss = 0.0
        for image, text, label, _index in self.train_loader:
            start_time = time.time()
            self.global_step += 1

            image = image.float().to(self.rank, non_blocking=True)
            text  = text.to(self.rank, non_blocking=True)
            label = label.to(self.rank, non_blocking=True)

            hash_img, hash_text = self.model(image, text)
            loss = self.hyp(hash_img, hash_text, label)
            all_loss += loss

            self.optimizer.zero_grad()
            self.optimizer_loss.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.optimizer_loss.step()

            self.total_time += time.time() - start_time

        avg_loss = all_loss.data / len(self.train_loader)
        lrs = "-".join(f"{lr:.9f}" for lr in sorted(set(self.optimizer.get_lr())))
        self.logger.info(
            f">>>>>> [{epoch}/{self.args.epochs}] "
            f"loss: {avg_loss}, lr: {lrs}, time: {self.total_time}"
        )

    def train(self):
        self.logger.info("Start training.")
        for epoch in range(self.args.epochs):
            self.train_epoch(epoch)
            self.valid(epoch)
        self.logger.info(
            f">>>>>>> FINISHED. "
            f"Best I->T epoch: {self.best_epoch_i}, mAP: {self.max_mapi2t}; "
            f"Best T->I epoch: {self.best_epoch_t}, mAP: {self.max_mapt2i}"
        )


    def get_code(self, data_loader, length: int):
        """Encode a split into sign-binarized hash codes."""
        img_buffer  = torch.empty(length, self.args.output_dim, dtype=torch.float).to(self.rank)
        text_buffer = torch.empty(length, self.args.output_dim, dtype=torch.float).to(self.rank)
        encoder_time = 0.0

        for image, text, _label, index in tqdm(data_loader):
            start = time.time()
            image = image.to(self.rank, non_blocking=True)
            text  = text.to(self.rank, non_blocking=True)
            index = index.numpy()

            image_hash = torch.sign(self.model.encode_image(image))
            text_hash  = torch.sign(self.model.encode_text(text))
            encoder_time = time.time() - start

            img_buffer[index, :]  = image_hash.data
            text_buffer[index, :] = text_hash.data

        return img_buffer, text_buffer, encoder_time

    def test(self, mode_name: str = "i2t"):
        if not self.args.pretrained:
            raise RuntimeError(
                "test() requires a trained model: please set --pretrained."
            )
        self.change_state(mode="valid")
        save_dir = os.path.join(self.args.save_dir, "PR_cruve")
        os.makedirs(save_dir, exist_ok=True)

        query_img,     query_txt,     _ = self.get_code(self.query_loader,     self.args.query_num)
        retrieval_img, retrieval_txt, _ = self.get_code(self.retrieval_loader, self.args.retrieval_num)

        mAPi2t = calc_map_k(query_img, retrieval_txt, self.query_labels, self.retrieval_labels, 500, self.rank)
        mAPt2i = calc_map_k(query_txt, retrieval_img, self.query_labels, self.retrieval_labels, 500, self.rank)
        mAPi2i = calc_map_k(query_img, retrieval_img, self.query_labels, self.retrieval_labels, 500, self.rank)
        mAPt2t = calc_map_k(query_txt, retrieval_txt, self.query_labels, self.retrieval_labels, 500, self.rank)
        self.max_mapt2i = max(self.max_mapt2i, mAPt2i)

        self.logger.info(
            f">>>>>> MAP(i->t): {mAPi2t}, MAP(t->i): {mAPt2i}, "
            f"MAP(t->t): {mAPt2t}, MAP(i->i): {mAPi2i}"
        )

        self._dump_mat(query_img, query_txt, retrieval_img, retrieval_txt,
                       mode_name=mode_name, save_dir=save_dir)
        self.logger.info(">>>>>> saved retrieval matrices.")


    def valid(self, epoch: int):
        self.logger.info("Validation.")
        self.change_state(mode="valid")

        query_img,     query_txt,     q_t = self.get_code(self.query_loader,     self.args.query_num)
        retrieval_img, retrieval_txt, r_t = self.get_code(self.retrieval_loader, self.args.retrieval_num)

        mAPi2t = calc_map_k(query_img, retrieval_txt, self.query_labels, self.retrieval_labels, 500, self.rank)
        mAPt2i = calc_map_k(query_txt, retrieval_img, self.query_labels, self.retrieval_labels, 500, self.rank)
        mAPi2i = calc_map_k(query_img, retrieval_img, self.query_labels, self.retrieval_labels, 500, self.rank)
        mAPt2t = calc_map_k(query_txt, retrieval_txt, self.query_labels, self.retrieval_labels, 500, self.rank)

        if self.max_mapi2t < mAPi2t:
            self.best_epoch_i = epoch
            self.save_mat(query_img, query_txt, retrieval_img, retrieval_txt, mode_name="i2t")
        self.max_mapi2t = max(self.max_mapi2t, mAPi2t)

        if self.max_mapt2i < mAPt2i:
            self.best_epoch_t = epoch
            self.save_mat(query_img, query_txt, retrieval_img, retrieval_txt, mode_name="t2i")
        self.max_mapt2i = max(self.max_mapt2i, mAPt2i)

        self.logger.info(
            f">>>>>> [{epoch}/{self.args.epochs}], "
            f"MAP(i->t): {mAPi2t}, MAP(t->i): {mAPt2i}, "
            f"MAP(t->t): {mAPt2t}, MAP(i->i): {mAPi2i}, "
            f"MAX MAP(i->t): {self.max_mapi2t}, MAX MAP(t->i): {self.max_mapt2i}, "
            f"query_encoder_time: {q_t}, retrieval_encoder_time: {r_t}"
        )


    def save_mat(self, query_img, query_txt, retrieval_img, retrieval_txt,
                 mode_name: str = "i2t"):
        save_dir = os.path.join(self.args.save_dir, "PR_cruve")
        os.makedirs(save_dir, exist_ok=True)
        self._dump_mat(query_img, query_txt, retrieval_img, retrieval_txt,
                       mode_name=mode_name, save_dir=save_dir)
        self.logger.info(f">>>>>> saved best {mode_name} retrieval matrices.")

    def _dump_mat(self, query_img, query_txt, retrieval_img, retrieval_txt,
                  mode_name: str, save_dir: str):
        result = {
            "q_img": query_img.cpu().detach().numpy(),
            "q_txt": query_txt.cpu().detach().numpy(),
            "r_img": retrieval_img.cpu().detach().numpy(),
            "r_txt": retrieval_txt.cpu().detach().numpy(),
            "q_l":   self.query_labels.numpy(),
            "r_l":   self.retrieval_labels.numpy(),
        }
        fname = f"{self.args.output_dim}-SARA-{self.args.dataset}-{mode_name}.mat"
        scio.savemat(os.path.join(save_dir, fname), result)