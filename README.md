# OnTouch

## Air Tower Server Configuration (optional based on project)

1. Connect to the **UTN VPN**.  
2. Edit your SSH config file using the nano command and add the following:

   Host air_tower  
     HostName 172.29.4.11  
     User <your user>  
     ForwardX11 yes  

3. Connect to the Air Tower server using:

   ssh youruser@air_tower  

---

## Franka Machine Connection Configuration

1. In the same SSH config file, add the following:

   Host frankamachine  
     HostName 192.168.0.237  
     User robot4  
     IdentityFile ~/.ssh/id_rsa  
     IdentitiesOnly yes  
     ForwardX11 yes  
     ForwardX11Trusted yes  

2. To connect to the desktop interface:

     192.168.104.1/desk - adapting according to system using.

---

## Virtual Environment Setup

1. Create a virtual environment (example using Python venv):

   python3 -m venv venv  
   source venv/bin/activate  

2. Before installing dependencies from requirements.txt, install PyTorch with CUDA support:

   pip install --no-cache-dir --force-reinstall \
       torch torchvision torchaudio \
       --index-url https://download.pytorch.org/whl/cu121  

3. Then install the remaining dependencies:

   pip install -r requirements.txt  


TODO: Document on directories and methods used





  Documentation coming soon. Please give us a mention if you find our code useful.
  
# References

- **Jülg, T., Krack, P., & Walter, F.** (2025, September 4). *Robot Control Stack: A Lightweight Framework for Scalable Robotics Simulation, Experimentation and Learning*. TechRxiv.

- **RoMa**: Robust Dense Feature Matching.  
  *Paper:* Edstedt, J., Sun, Q., Bökman, G., Wadenbäck, M., & Felsberg, M. (2023). *RoMa: Robust Dense Feature Matching*. arXiv preprint arXiv:2305.15404.  
  [Project Page](https://parskatt.github.io/RoMa/)  

- **SAM 2 (Segment Anything Model 2)**  
  *Paper:* Ravi, N., Gabeur, V., Hu, Y-T., Hu, R., Ryali, C., Ma, T., Khedr, H., Rädle, R., Rolland, C., Gustafson, L., Mintun, E., Pan, J., Alwala, K. V., Carion, N., Wu, C.-Y., Girshick, R., Dollár, P., & Feichtenhofer, C. (2024). *SAM 2: Segment Anything in Images and Videos*. arXiv preprint arXiv:2408.00714.  
  [GitHub](https://github.com/facebookresearch/sam2)  

- **CoTracker**: Tracking points with transformers.  
  *Paper:* Karaev, N., Rocco, I., Graham, B., Neverova, N., Vedaldi, A., & Rupprecht, C. (2023). *CoTracker: It is Better to Track Together*. arXiv preprint arXiv:2307.07635.  
  [Project Page](https://co-tracker.github.io/)  

- **Sparsh**: Self-supervised touch representations for vision-based tactile sensing.  
  *Paper:* Higuera, C., Sharma, A., Bodduluri, C. K., Fan, T., Lancaster, P., Kalakrishnan, M., Kaess, M., Boots, B., Lambeta, M., Wu, T., & Mukadam, M. (2024). *Sparsh: Self-supervised touch representations for vision-based tactile sensing*. arXiv:2410.24090.  
  [Project Page](https://sparsh-ssl.github.io/) and [GitHub](https://github.com/facebookresearch/sparsh)

- **DIGIT**: A Novel Design for a Low-Cost Compact High-Resolution Tactile Sensor with Application to In-Hand Manipulation.  
  *Paper:* Lambeta, M., Chou, P.-W., Tian, S., Yang, B., Maloon, B., Most, V. R., Stroud, D., Santos, R., Byagowi, A., Kammerer, G., Jayaraman, D., & Calandra, R. (2020). *DIGIT: A Novel Design for a Low-Cost Compact High-Resolution Tactile Sensor with Application to In-Hand Manipulation*. IEEE Robotics and Automation Letters (RA-L), 5(3), 3838–3845.  
  [GitHub](https://github.com/facebookresearch/digit)  

- **Tacto**: Simulation of vision-based tactile sensors.  
  *Paper:* Wang, S., Lambeta, M., Chou, P.-W., & Calandra, R. (2020). *Tacto: A Fast, Flexible, and Open-source Simulator for High-Resolution Vision-based Tactile Sensors*. arXiv preprint arXiv:2012.08495.  
  [GitHub](https://github.com/facebookresearch/tacto)  
