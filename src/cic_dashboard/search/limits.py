"""Topes de búsquedas semánticas: cada una son llamadas que se cobran a la llave de DashScope.

La app corre en un solo proceso, así que un contador en memoria lo comparten todas las
sesiones; se reinicia con el contenedor, lo que solo puede dar unas búsquedas de más.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from enum import StrEnum

HOUR, DAY = 3600.0, 86400.0
# Con la idea más larga, una búsqueda cuesta ~$0.0017 (el reranker cobra la idea por cada
# uno de los 100 títulos): estos topes dejan el gasto en ~$5.10 al día como máximo.
# Abrir un perfil o pedir áreas cercanas también cuenta. El tope por visitante es por IP, y
# un salón o el campus pueden salir por una sola: 60 deja buscar a un grupo entero.
PER_CLIENT_PER_HOUR = 60
GLOBAL_PER_HOUR = 600
GLOBAL_PER_DAY = 3000
# Con el índice ya preparado, cada búsqueda en curso suma ~5 MB y ~0.1 s de CPU; el tope
# acota memoria y CPU si llegan muchas a la vez. Las demás esperan su turno.
SEARCHES_AT_ONCE = 4
# Cada tope alcanzado queda en el log, sin la IP: así se ve si los topes se quedan cortos.
log = logging.getLogger("cic.topes")


class LimitReason(StrEnum):
    """Which limit a search reached. The values are what the server log shows."""

    DAY = "día"
    HOUR = "hora"
    CLIENT = "visitante"


class SearchLimiter:
    """Ventanas deslizantes por visitante, por hora y por día, seguras entre hilos."""

    def __init__(
        self,
        *,
        per_client_per_hour: int = PER_CLIENT_PER_HOUR,
        global_per_hour: int = GLOBAL_PER_HOUR,
        global_per_day: int = GLOBAL_PER_DAY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_client_per_hour = per_client_per_hour
        self.global_per_hour = global_per_hour
        self.global_per_day = global_per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._searches: deque[float] = deque()
        self._clients: dict[str, deque[float]] = {}

    def allow(self, client: str) -> LimitReason | None:
        """Registra una búsqueda si cabe en los topes; si no, devuelve cuál se alcanzó."""
        with self._lock:
            # El reloj se lee con el candado puesto: así las ventanas quedan en orden aunque
            # dos hilos lleguen a la vez, y drop_before() puede podar solo por la izquierda.
            now = self.clock()
            drop_before(self._searches, now - DAY)
            for key in list(self._clients):
                drop_before(self._clients[key], now - HOUR)
                if not self._clients[key]:
                    del self._clients[key]
            mine = self._clients.get(client, deque())
            limit: LimitReason | None = None
            if len(self._searches) >= self.global_per_day:
                limit = LimitReason.DAY
            elif sum(1 for t in self._searches if t > now - HOUR) >= self.global_per_hour:
                limit = LimitReason.HOUR
            elif len(mine) >= self.per_client_per_hour:
                limit = LimitReason.CLIENT
            if limit:
                log.warning("tope alcanzado: %s", limit)
                return limit
            self._searches.append(now)
            mine.append(now)
            self._clients[client] = mine
            return None


def drop_before(times: deque[float], cutoff: float) -> None:
    """Quita de la izquierda los momentos anteriores a `cutoff` (la ventana va ordenada)."""
    while times and times[0] <= cutoff:
        times.popleft()


def client_key(headers: Mapping[str, str], ip_address: str | None) -> str:
    """Quién busca: la IP real que pone Cloudflare o, sin Cloudflare, la de la conexión.

    Detrás de Nginx Proxy Manager, la IP de la conexión es la del proxy. CF-Connecting-IP
    solo es confiable si al servidor únicamente llega Cloudflare (ver Seguridad en el README).
    """
    forwarded = headers.get("CF-Connecting-IP", "").strip()
    return forwarded or ip_address or "sin-ip"
