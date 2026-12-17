# Despliegue 24/7 en Oracle Cloud Always Free ($0.00/mes)

## 1. Crear VM gratuita en Oracle Cloud (OCI)
1. Crea tu cuenta en Oracle Cloud y selecciona región cercana a EE. UU. (p. ej. **US East (Ashburn)**).
2. Crea una Compute Instance con imagen **Ubuntu 24.04** y shape **Always Free Eligible**:
   - `VM.Standard.A1.Flex` (ARM Ampere, 1–2 OCPU, 6–12 GB RAM — sobrado para THERMOS) o `VM.Standard.E2.1.Micro` (AMD).
3. Abre puerto SSH (`22`) y descarga tu llave privada `.key`.

## 2. Instalar THERMOS en la VM
```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip
git clone https://github.com/anthonyboy15/Thermos.git ~/Thermos
cd ~/Thermos
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e .
```

## 3. Configurar `.env` (nunca subir a Git)
```bash
cat << 'EOF' > ~/Thermos/.env
OPENCODE_API_KEY="tu_clave_opencode_go"
EOF
chmod 600 ~/Thermos/.env
```

## 4. Activar servicio `systemd` 24/7
```bash
mkdir -p ~/Thermos/artifacts/phase2_shadow
sudo cp ~/Thermos/deploy/thermos-shadow.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now thermos-shadow.service
sudo systemctl status thermos-shadow.service
```

## 5. Monitoreo en vivo
```bash
tail -f ~/Thermos/artifacts/phase2_shadow/service.log
tail -n 5 ~/Thermos/artifacts/phase2_shadow/shadow_ledger.jsonl
```
