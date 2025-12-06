import logging
import time
from typing import Dict, Optional

import requests

logger = logging.getLogger(__name__)


class OQMDAPI:
    """Interface to the Open Quantum Materials Database (OQMD) REST API."""
    
    BASE_URL = "http://oqmd.org/oqmdapi"
    FORMATION_ENERGY_ENDPOINT = f"{BASE_URL}/formationenergy"
    
    def __init__(self, delay: float = 0.5, timeout: int = 30):
        self.delay = delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({'Accept': 'application/json'})
        
    def query_materials(
        self,
        limit: int = 100,
        offset: int = 0,
        n_elements: Optional[int] = None,
        formation_energy_filter: Optional[tuple] = None,
    ) -> Dict:
        """Query OQMD formation energy API."""
        default_fields = 'name,entry_id,spacegroup,ntypes,band_gap,delta_e,volume,unit_cell'
        filter_parts = []
        
        if n_elements is not None:
            filter_parts.append(f"ntypes={n_elements}")
        
        if formation_energy_filter:
            min_fe, max_fe = formation_energy_filter
            filter_parts.append(f"delta_e>={min_fe}")
            filter_parts.append(f"delta_e<={max_fe}")

        
        params = {
            'fields': default_fields,
            'limit': limit,
            'offset': offset,
            'format': 'json'
        }
        
        if filter_parts:
            params['filter'] = "&".join(filter_parts)
        
        try:
            response = self.session.get(self.FORMATION_ENERGY_ENDPOINT, params=params, timeout=self.timeout)
            response.raise_for_status()
            time.sleep(self.delay)
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error querying OQMD API: {e}")
            raise
    
    def extract_compound_data(self, compound: Dict) -> Optional[Dict]:
        """Extract data from compound entry."""
        try:
            formation_energy = compound.get('delta_e', None)
            if formation_energy is None:
                return None
            
            return {
                'formula': compound.get('name', ''),
                'n_elements': compound.get('ntypes', None),
                'formation_energy_per_atom': formation_energy,
                'space_group': compound.get('spacegroup', None),
                'band_gap': compound.get('band_gap', None),
                'volume': compound.get('volume', None),
                'entry_id': compound.get('entry_id', None),
                'unit_cell': compound.get('unit_cell', None)
            }
        except Exception as e:
            logger.warning(f"Error extracting compound data: {e}")
            return None
