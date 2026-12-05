### Data Privacy and Security

This project uses publicly available PIMA Indians Diabetes and Wisconsin Breast Cancer datasets to simulate a multi-hospital Federated Learning environment.

In the simulated environment, datasets are partitioned across five independent hospital clients to demonstrate decentralized model training and Federated Averaging (FedAvg).

**Real-world deployment considerations:**
- Patient records remain within individual hospital infrastructure.
- Only model parameters or updates are communicated with the central aggregation server.
- Differential Privacy mechanisms are incorporated to reduce the risk of information leakage.
- Secure aggregation and appropriate access controls would be required for production deployment.

No real patient or hospital-confidential data is included in this repository.
