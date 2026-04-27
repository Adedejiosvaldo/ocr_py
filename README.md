# Surya OCR Service - Deployment Guide

This is the simplified deployment guide for running the Python OCR API using IIS and HttpPlatformHandler on a Windows Server.

## 1. Move Files to Server
Copy your project folder to your deployment directory on the server (e.g., `F:\ocrscanpy`).

## 2. Setup Python & Environment
1. Install **Python 3.12** on the server.
2. Open Command Prompt and navigate to your deployment folder:
   ```cmd
   F:
   cd F:\ocrscanpy
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```cmd
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
4. Create the logs directory (required by web.config):
   ```cmd
   mkdir F:\ocrscanpy\logs
   ```

## 3. Setup IIS
This app is hosted on IIS using the **HttpPlatformHandler**. 

1. Install [HttpPlatformHandler v1.2](https://www.iis.net/downloads/microsoft/httpplatformhandler) via the Web Platform Installer or manual download.
2. In IIS Manager, create a new Website pointing to `F:\ocrscanpy`.
3. **Application Pool**: Ensure the Application Pool for this website is set to **No Managed Code**.
4. **Permissions**: Grant the `IIS_IUSRS` group Read/Execute/Modify permissions on the `F:\ocrscanpy` folder (specifically so it can write to the `logs` directory and execute python).

## 4. Configuration (`web.config`)
A `web.config` is included in the project root. 
- **Process Path**: It points to `F:\ocrscanpy\.venv\Scripts\python.exe`.
- **Environment Variables**: Critical tuning flags (like `OCR_ENABLE_THRESHOLD=0` for watermarks and `OCR_WORKERS=1` to prevent CPU throttling) are explicitly defined in the `<environmentVariables>` section of the `web.config`.

## 5. Verify Health
Once the website is running in IIS, you can verify it:
- **Swagger UI**: `http://<your-server-ip>:<port>/docs`
- **Health Check**: `http://<your-server-ip>:<port>/health`
