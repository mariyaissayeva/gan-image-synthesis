# GAN Image Synthesis on Fashion-MNIST

A GAN that learns to generate garment images from random noise.

## What the notebook does

The notebook builds a generator and a discriminator from scratch in PyTorch and trains them adversarially on Fashion-MNIST, which torchvision downloads automatically. Both networks are fully connected: the generator maps a 100-dimensional noise vector through layers of 256, 512, and 1024 units (each with BatchNorm and LeakyReLU) up to a 28x28 image with a Tanh output, and the discriminator maps the flattened image through 512 and 256 units down to a single real-or-fake probability.

Training runs for 12 epochs at batch size 128 with binary cross-entropy loss and Adam (learning rate 2e-4, beta1 of 0.5). To keep the adversarial game stable, real labels are smoothed to 0.9, both networks use LeakyReLU activations, the generator uses BatchNorm, and a step scheduler decays both learning rates by 20% every 10 epochs. A fixed noise batch is reused throughout training so the generator's progress can be watched on the same inputs, and sample grids are saved along the way. After training, the notebook plots the generator and discriminator loss curves and generates a final grid of samples from fresh noise.

## Results

Over 12 epochs the two losses settle into a rough balance (discriminator around 1.3, generator around 1.0), which is the pattern you want to see in a stable adversarial run, and the generated samples show recognizable garment shapes.

## Tech

Python, PyTorch, torchvision

## Notes

The losses settle into balance because label smoothing, BatchNorm, and LeakyReLU keep either network from overpowering the other. The biggest limitation is the fully connected architecture, which loses spatial detail that convolutional layers would keep. Switching to a DCGAN design and training longer on a GPU would give sharper images. GANs like this can be used for data augmentation and synthetic image generation where real samples are expensive to collect.
