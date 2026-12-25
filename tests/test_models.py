import unittest
import torch
from cnn_lab.cifar import CifarCNN, augment
from cnn_lab.visualize import grad_cam
from cnn_lab.app import app


class ModelTests(unittest.TestCase):
    def test_cifar_shapes_and_augmentation(self):
        torch.set_num_threads(2)
        x = torch.randn(4,3,32,32)
        transformed = augment(x,torch.Generator().manual_seed(42))
        self.assertEqual(tuple(transformed.shape),(4,3,32,32))
        self.assertEqual(tuple(CifarCNN()(transformed).shape),(4,10))

    def test_gradcam_shape(self):
        model=CifarCNN().eval()
        cam,label=grad_cam(model,torch.randn(1,3,32,32),model.blocks[-1].conv2)
        self.assertEqual(cam.shape,(4,4))
        self.assertTrue(0 <= label < 10)

    def test_flask_home_and_missing_upload(self):
        with app.test_client() as client:
            self.assertEqual(client.get("/").status_code,200)
            self.assertIn(b"Choose a leaf image first",client.post("/",data={}).data)


if __name__ == "__main__":
    unittest.main()
