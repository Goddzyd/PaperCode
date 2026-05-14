from train.hash_train import Trainer

if __name__ == "__main__":
    trainer = Trainer(rank=0)
    trainer.args.is_train = True
    trainer.args.pretrained = "./ViT-B-32.pt"
    trainer.train()
    trainer.test("i2t")
    trainer.test("t2i")
