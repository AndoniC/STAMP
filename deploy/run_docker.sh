#!/bin/bash
# Arranque del contenedor stamp-api (docker-compose.yaml: command). Igual que parkedge_v1.0/deploy/run_docker.sh.
#
# "systemctl start" solo funciona si systemd es el PID 1 del contenedor, así que no se puede lanzar el
# servicio desde este script. Lo que se hace es:
#   1. volcar el entorno del contenedor (STAMP_*, RF_HOME, PATH...) en /etc/default/stamp-api, porque
#      systemd no se lo pasa a los servicios (la unidad lo lee con EnvironmentFile).
#   2. crear el usuario "stamp" con el UID:GID del host (STAMP_UID/STAMP_GID) y hacer que el servicio corra
#      con él, para que lo que escribe la API en el repositorio no quede como root.
#   3. habilitar stamp-api.service (lo mismo que "systemctl enable": enlace en multi-user.target.wants).
#      La unidad (deploy/api_docker.service) la monta docker-compose.yaml como volumen, por eso no se puede
#      hacer en el build de la imagen.
#   4. ceder el PID 1 a systemd (exec), que arranca stamp-api.service al llegar a multi-user.target.
#      Así valen systemctl y journalctl dentro del contenedor:
#        docker exec -it stamp-api systemctl restart stamp-api
#        docker exec -it stamp-api journalctl -u stamp-api -f
set -e

UNIT=stamp-api.service

# 1. Entorno para el servicio. Fuera lo que es propio de esta shell o lo pone systemd.
env | grep -vE '^(HOSTNAME|PWD|OLDPWD|SHLVL|_|TERM|container|STAMP_UID|STAMP_GID)=' > /etc/default/stamp-api

# 2. Usuario del servicio.
mkdir -p "/etc/systemd/system/${UNIT}.d"
if [ -n "${STAMP_UID}" ] && [ "${STAMP_UID}" != "0" ]; then
    gid="${STAMP_GID:-${STAMP_UID}}"
    getent group stamp > /dev/null || groupadd -o -g "${gid}" stamp
    id stamp > /dev/null 2>&1 || useradd -o -u "${STAMP_UID}" -g "${gid}" -d /tmp -M -s /usr/sbin/nologin stamp
    printf '[Service]\nUser=stamp\nGroup=stamp\nEnvironment="USER=stamp"\n' > "/etc/systemd/system/${UNIT}.d/user.conf"
else
    rm -f "/etc/systemd/system/${UNIT}.d/user.conf"
fi

# 3. Habilitar el servicio.
mkdir -p /etc/systemd/system/multi-user.target.wants
ln -sf "/etc/systemd/system/${UNIT}" "/etc/systemd/system/multi-user.target.wants/${UNIT}"

# 4. /lib/systemd/systemd en vez de /sbin/init: /sbin/init lo instala systemd-sysv, que la imagen no tiene
#    garantizado.
exec /lib/systemd/systemd
