## HW 3: Deploying a Machine Learning Model to the Cloud (Virtual Machine and/or Serverless)

The goal of this homework is to **take the model you trained in HOMEWORK_1.MD and served in HOMEWORK_2.MD and make it available in the cloud**, so that it can be called from any machine over the internet.

This homework has **two independent parts**. You can choose one of them, or do both:
* **Part A: Virtual machine deployment** (e.g. AWS EC2, Google Compute Engine, Azure Virtual Machines): **1 point**
* **Part B: Serverless deployment** (e.g. AWS Lambda, Google Cloud Run / Cloud Functions, Azure Functions): **1 point**

You can use **any cloud provider** (AWS, Google Cloud, Azure, ...) for either part. The classes and the reference code use AWS, so AWS is the easiest path, but it is not required.

**Reference code** from the classes: https://github.com/jangruszczynski-courses/MLOps-AWS-Classes
* `triton_example/`: Triton + ONNX model in a Docker image, pushed to ECR and run on an EC2 instance (Part A).
* `lambda-example/`: a Python function packaged as a container image, pushed to ECR, deployed to Lambda and called through boto3 or a public Function URL (Part B).

### Example flow, Part A (virtual machine):
* Containerize the serving setup from HOMEWORK_2.MD (BentoML, Triton, TorchServe, LitServe, ...) with Docker and test it locally.
* Get the image onto the VM: push it to a container registry (ECR / Artifact Registry / ACR) and pull it on the VM, or copy the project to the VM and build it there.
* Launch a VM (a CPU instance is enough), open the port of your service in the security group / firewall (preferably only for your IP) and run the container.
  * *Free tier hint:* free-tier VMs (e.g. AWS `t3.micro`, GCP `e2-micro`) have only ~1 GB of RAM and a small disk. The Triton image from the classes (~10 GB) will not fit there, so prefer a small model (ONNX) and a lightweight server (e.g. BentoML, LitServe or FastAPI + ONNX Runtime), and add a swap file if you run out of memory.
* Send an inference request from your laptop to the VM's public IP.

### Example flow, Part B (serverless):
* Write a handler that loads the model and returns a prediction for the request payload. **Load the model outside the handler** (once per container), not on every invocation.
* Package the handler and the **model weights** into a container image (e.g. based on `public.ecr.aws/lambda/python`) and test it locally with the runtime interface emulator.
* Push the image to a container registry and create the function from it. Set enough memory and a long enough timeout, model loading on a cold start takes time.
* Expose the function over HTTP (e.g. a Lambda Function URL or API Gateway) and send an inference request from your laptop.

### Additional organization information:
* If possible, please don't copy whole solutions outright.
* Please upload your code to the same repository as the previous homeworks (or a new one, linked from it).
* **Watch your costs:** stop or terminate the VM after the demo, delete unused container images, and set a billing alert/budget in your cloud account.
* Never commit access keys, `.pem` files or other credentials to the repository.

### Acceptance Criteria:
**Part A (virtual machine), 1 point:**
* The Dockerfile / serving code and the client script are in the repository.
* **Live demo:** you send a request from your machine to the remote server and get a valid model prediction back.
* **Live demo:** you connect to the VM over SSH and show the server logs in the terminal (e.g. `docker logs -f <container>`), where the request you just sent is visible.

**Part B (serverless), 1 point:**
* The handler, the Dockerfile and the client script are in the repository.
* **Live demo:** you send a request to the serverless endpoint and get a valid model prediction back.
* **Live demo:** you show the function's logs for that request (e.g. AWS CloudWatch Logs, Google Cloud Logging, Azure Monitor / Application Insights).

### Presentation Guidelines:
The acceptance criteria above apply to the whole group. Additionally, a small subset of students can present their results in front of the whole group.

5 minute presentation (no slides necessary). Instead of describing your setup, **run the 2 obligatory experiments below on your deployment and show their results**. If you completed both parts, run them on both deployments and compare. All experiments fit in the free tier of AWS, Google Cloud or Azure.

**Obligatory experiment 1: Where does the time go?**
* Compare the latency measured by the client with the inference time logged on the server. How much is network, TLS, (de)serialization and the model itself?
* *Part A (VM):* log the inference time in your service and read it with `docker logs` over SSH.
* *Part B (serverless):* the logs already contain the duration of every invocation (on AWS, the `REPORT` line in CloudWatch: `Duration`, `Init Duration`, `Max Memory Used`). Compare it with what your client measured.

**Obligatory experiment 2: Burst test**
* Send a burst of concurrent requests (e.g. 50–100 at once) with the load-testing script from HOMEWORK_2.MD and report the throughput, p95 latency and the number of failed requests.
* *Part A (VM):* watch the CPU and memory usage on the VM during the burst (`htop`, `docker stats`). Where does the VM saturate, and what happens to the requests that don't fit?
* *Part B (serverless):* serverless scales out by starting new instances. How many cold starts did you get (check the logs)? Were any requests throttled? (New AWS accounts can have a low concurrency limit, which is a result worth showing too.)

**Optional extra experiments** (if you have time left in the 5 minutes):
* **Cold start vs. warm start (Part B):** measure the latency of the first request after the function has been idle for a while and of the following ones. Using the logs, show how much of the cold start is loading the model. Does a smaller image (ONNX Runtime instead of full PyTorch, fewer dependencies) shorten it?
* **VM vs. serverless break-even (pen and paper, no cloud costs):** using your measured latencies and the provider's price list (outside the free tier), compute the monthly cost of both deployments as a function of traffic. At how many requests per day does the always-on VM become cheaper than serverless?

In addition, briefly describe the **main problems you encountered** (for others to learn from your mistakes), e.g. IAM permissions, image architecture (`arm64` vs. `amd64`), image size limits, timeouts.

#### Tryhard section (optional, for presenters who want to go above&beyond, not obligatory to obtain points, just aura points):
Pick any of the challenges below:
* **Infrastructure as code:** create the deployment with AWS CDK, Terraform or Pulumi, and show that you can destroy and recreate it with one command.
* **Kill the cold start:** try a keep-warm ping (e.g. a scheduled EventBridge rule) or a smaller model format, and show the before/after numbers. (Provisioned concurrency also works, but it is not in the free tier.)
* **Predict before you reveal:** before showing the results of your experiment, ask the group to guess which deployment was faster or cheaper.
* **One-sentence takeaway:** finish with a single concrete lesson on when you would choose a VM and when serverless.

### Grading:
* Part A (virtual machine deployment) yields **1 point**.
* Part B (serverless deployment) yields **1 point**.
* You can do one part (1 point) or both (2 points).
* The presentation yields **1 additional point**.

### Deadline:
* The homework was published on 05.12.2026, so the deadline is **21.12.2026**.
* Submitting the homework late yields a one-time penalty of **0.5 points** for your first late homework, and a one-time penalty of **0.25 points** for each consecutive late homework.

### Useful links:
* https://github.com/jangruszczynski-courses/MLOps-AWS-Classes
* https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/EC2_GetStarted.html
* https://docs.aws.amazon.com/lambda/latest/dg/images-create.html
* https://docs.aws.amazon.com/lambda/latest/dg/urls-configuration.html
* https://docs.aws.amazon.com/lambda/latest/dg/monitoring-cloudwatchlogs.html
* https://docs.aws.amazon.com/lambda/latest/dg/configuration-memory.html
* https://cloud.google.com/run/docs/quickstarts/build-and-deploy/deploy-python-service
* https://learn.microsoft.com/en-us/azure/azure-functions/functions-create-container-registry
* https://aws.amazon.com/lambda/pricing/
