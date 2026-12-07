import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class PolymarketClient:

    GAMMA = "https://gamma-api.polymarket.com"
    CLOB = "https://clob.polymarket.com"
    DATA = "https://data-api.polymarket.com"

    def __init__(self):
        self.session = requests.Session()

        retry = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            respect_retry_after_header=True
        )

        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)

    def _get(self, url, params=None):
        response = self.session.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()
        return response.json()

    def get_market(self, slug):
        return self._get(
            f"{self.GAMMA}/markets/slug/{slug}"
        )

    def get_price_history(
        self,
        asset_id,
        start_ts,
        end_ts,
        fidelity=1
    ):
        return self._get(
            f"{self.CLOB}/prices-history",
            params={
                "market": str(asset_id),
                "startTs": start_ts,
                "endTs": end_ts,
                "fidelity": fidelity
            }
        )

    def get_resolution(self, condition_id):
        return self._get(
            f"{self.DATA}/v2/resolutions",
            params={"condition": condition_id}
        )

    def close(self):
        self.session.close()
