"""Installed authority records, changed only by a reviewed application update.

Representability is not evidence applicability or an enabled automatic scope.
T188 and T191 supply the finite applicable rules and recipe target enumeration.
"""

POLICY_REGISTRY = (
    '{"policy":{"checker_sha256":null,"comparison_sha256":null,"criteria_sha256":null,'
    '"format":"latinitas-automatic-policy","id":"v050-disabled","revision":"1","scope":[], '
    '"support_registry_sha256":null,"version":1,"versions_sha256":null},'
    '"state":"disabled","authorization":null}',
    '{"authorization":{"action":"enable","approved_at":"2026-12-04T14:30:57Z","approved_by":"maintainer:f'
    "mezza:2026-12-04 bounded-T200 instruction; coordinator:T-01a1d1a5-1333-7120-9647-233e76eb0a44:2026-1"
    '2-04T14:30:57Z","evaluation_report_sha256":"d01029e2b0662286c982f5c68e9974ad8db9d0bab13f958c2c5bbaa7'
    'acddb21e","format":"latinitas-policy-authorization","policy_sha256":"8caf74250bc5c6d460d1b0f2faea1f6'
    '0b5032feb5b178c59d553824cf25eda06","supersedes":null,"version":1},"policy":{"checker_sha256":"96387e'
    'c708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2","comparison_sha256":"96387ec708eb8eb94b2'
    'e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2","criteria_sha256":"725f2f0d985207ecefc1a305d73a29b6f4'
    '49e86b1eaf1148e7d47948d774baf6","format":"latinitas-automatic-policy","id":"v050-bounded-de-20261204'
    '-verb_production","members":["3c9615e1872d5fd5ef429483042178e6f0c3d12b5738c1ad45ab92663024a0bc","c9c'
    'f2c3198f370f4abd41f8b36a9a8253c6dc0734b926732cb8f40ab7853325f"],"revision":"1","scope":[{"claim_clas'
    's":"label","language":"de","material":"source-form/1","recipe":"verb_production"}],"support_registry'
    '_sha256":"d3f72931d12d56810fe22f6f833849e5ef710979a4fba2994c6e8bd935c20442","version":2,"versions_sh'
    'a256":"0054dd8b6dfb6abff9a207bf4fc9259e6abd2c20435f842d73c0e78398cca2c0"},"state":"enabled"}',
    '{"authorization":{"action":"enable","approved_at":"2026-12-04T14:30:57Z","approved_by":"maintainer:f'
    "mezza:2026-12-04 bounded-T200 instruction; coordinator:T-01a1d1a5-1333-7120-9647-233e76eb0a44:2026-1"
    '2-04T14:30:57Z","evaluation_report_sha256":"d01029e2b0662286c982f5c68e9974ad8db9d0bab13f958c2c5bbaa7'
    'acddb21e","format":"latinitas-policy-authorization","policy_sha256":"6c633a6260016c792a5c4d2e9f651f8'
    'd55585d8d615891840d4c13fb22658afd","supersedes":null,"version":1},"policy":{"checker_sha256":"96387e'
    'c708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2","comparison_sha256":"96387ec708eb8eb94b2'
    'e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2","criteria_sha256":"725f2f0d985207ecefc1a305d73a29b6f4'
    '49e86b1eaf1148e7d47948d774baf6","format":"latinitas-automatic-policy","id":"v050-bounded-de-20261204'
    '-noun_declension","members":["05809906b4f984afab946812058cdef15a08f416dad9ce867bbc53b41719644b","208'
    '0cbb096ee345a10f53bf4c961f0b7c0cdbefa3416286e569b53e0f0b1a80b","714fcb641c4f0d649950b9bcb792a4ff3da1'
    'bd6ab9c38543ea6f757a49666cf9","9841e41c755f8210e654f71bb04a36b5a581c2e94cbede3a12305a04ebc4e356","c2'
    '8c51b9c069ff4cb0199f846ffb8e94a3a5547b74ef6ba705e26bf89f37469d","c37b90b84636b71cc9a7f60f9903d01b946'
    '254e79339e64e7357488f0c8acc23"],"revision":"1","scope":[{"claim_class":"label","language":"de","mate'
    'rial":"source-form/1","recipe":"noun_declension"}],"support_registry_sha256":"d3f72931d12d56810fe22f'
    '6f833849e5ef710979a4fba2994c6e8bd935c20442","version":2,"versions_sha256":"3ff4d32cdb2bc27f86d9b5248'
    'bd783ba2481ffe42971dd8c3cefc963897f8d40"},"state":"enabled"}',
    '{"authorization":{"action":"enable","approved_at":"2026-12-04T14:30:57Z","approved_by":"maintainer:f'
    "mezza:2026-12-04 bounded-T200 instruction; coordinator:T-01a1d1a5-1333-7120-9647-233e76eb0a44:2026-1"
    '2-04T14:30:57Z","evaluation_report_sha256":"d01029e2b0662286c982f5c68e9974ad8db9d0bab13f958c2c5bbaa7'
    'acddb21e","format":"latinitas-policy-authorization","policy_sha256":"e855c85d8b91d1091daea89d8bffaba'
    '13da0ee8233cddc45a845bb3d9e4d26ff","supersedes":null,"version":1},"policy":{"checker_sha256":"96387e'
    'c708eb8eb94b2e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2","comparison_sha256":"96387ec708eb8eb94b2'
    'e2e63698209e4ef64069f8a6fef7e741d490dafc3c9f2","criteria_sha256":"725f2f0d985207ecefc1a305d73a29b6f4'
    '49e86b1eaf1148e7d47948d774baf6","format":"latinitas-automatic-policy","id":"v050-bounded-de-20261204'
    '-adjective_declension","members":["d6b19e317679cd552801cb1fca57c400adc73793668fd288171c0ad8b43f6362"'
    '],"revision":"1","scope":[{"claim_class":"label","language":"de","material":"source-form/1","recipe"'
    ':"adjective_declension"}],"support_registry_sha256":"d3f72931d12d56810fe22f6f833849e5ef710979a4fba29'
    '94c6e8bd935c20442","version":2,"versions_sha256":"d8939f69b7389c6e166eb32285ece4c7654d12893bb843a08e'
    'b3c5366fc620d4"},"state":"enabled"}',
    '{"authorization":{"action":"enable","approved_at":"2026-12-31T20:59:16Z","approved_by":"maintainer:f'
    "mezza:2026-12-31T20:59:16Z T-298 approval of exact digests and new IDs; coordinator:T-01a2a44a-a72c-"
    '759d-9d58-ce95d886744a:2026-12-31T20:59:43Z","evaluation_report_sha256":"d4593f8633533cf7524571c2c20'
    'b493336575e463e758d1b30aa83b1a32f9255","format":"latinitas-policy-authorization","policy_sha256":"0c'
    '2ff5edd68bc095057e820fd031ba0f976e22c0ebb7cf5830570a1a1f71c20b","supersedes":null,"version":1},"poli'
    'cy":{"checker_sha256":"0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea","comparison'
    '_sha256":"0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea","criteria_sha256":"89382'
    '01c0d60c97758cb7ba8615a2ca46ae3f8f952ff36cf3d014a4b98b367b6","format":"latinitas-automatic-policy","'
    'id":"v051-bounded-de-20261231-verb_production","members":["717490a92f95fcff90f38640987f9979ed254badb'
    '70c77afda8c531898828b21","fcf85f24ffb3581ff290f67250bb34e9f0c0ef2864cad2180ad96a4df8ab071d"],"revisi'
    'on":"1","scope":[{"claim_class":"label","language":"de","material":"source-form/1","recipe":"verb_pr'
    'oduction"}],"support_registry_sha256":"d3f72931d12d56810fe22f6f833849e5ef710979a4fba2994c6e8bd935c20'
    '442","version":2,"versions_sha256":"240410e79f4289fefe2ad5a81ec9fce0af4d429367ad70da2ec77a4708d42ae2'
    '"},"state":"enabled"}',
    '{"authorization":{"action":"enable","approved_at":"2026-12-31T20:59:16Z","approved_by":"maintainer:f'
    "mezza:2026-12-31T20:59:16Z T-298 approval of exact digests and new IDs; coordinator:T-01a2a44a-a72c-"
    '759d-9d58-ce95d886744a:2026-12-31T20:59:43Z","evaluation_report_sha256":"d4593f8633533cf7524571c2c20'
    'b493336575e463e758d1b30aa83b1a32f9255","format":"latinitas-policy-authorization","policy_sha256":"86'
    '8b7b7cb2d5971f30e7f55e37427a7d9e1db5d9a2ebe29aaabb3c1043599e32","supersedes":null,"version":1},"poli'
    'cy":{"checker_sha256":"0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea","comparison'
    '_sha256":"0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea","criteria_sha256":"89382'
    '01c0d60c97758cb7ba8615a2ca46ae3f8f952ff36cf3d014a4b98b367b6","format":"latinitas-automatic-policy","'
    'id":"v051-bounded-de-20261231-noun_declension","members":["0c326864b19266b6ca829804db36803aae54cdde4'
    '34455b14bca246d038a0907","3293324f6b392d41c8bf371ed60a0f1793f1c4e0aa3979942f2ccce7c3cbff18","487e702'
    '50ecaed0ba915fc1e00aa1afdfea06505524725efa677c355adf1f34c","5b21ce96f9fdd94f9c090d13c9f24d5afb8a0502'
    '6ab7dab076c6c7f29307bb9a","5ccc5d1057c326505d8cf1ae1aa919381564fa96093a23f85395a6ba5da35146","72070e'
    'cefd993f2fac584c30a4105f64e35304a74ba559d04940c3a595d97a5b"],"revision":"1","scope":[{"claim_class":'
    '"label","language":"de","material":"source-form/1","recipe":"noun_declension"}],"support_registry_sh'
    'a256":"d3f72931d12d56810fe22f6f833849e5ef710979a4fba2994c6e8bd935c20442","version":2,"versions_sha25'
    '6":"f961253870e8cf431abfac88f3b40f7473705315fac1eb314ec1918fdfb8d486"},"state":"enabled"}',
    '{"authorization":{"action":"enable","approved_at":"2026-12-31T20:59:16Z","approved_by":"maintainer:f'
    "mezza:2026-12-31T20:59:16Z T-298 approval of exact digests and new IDs; coordinator:T-01a2a44a-a72c-"
    '759d-9d58-ce95d886744a:2026-12-31T20:59:43Z","evaluation_report_sha256":"d4593f8633533cf7524571c2c20'
    'b493336575e463e758d1b30aa83b1a32f9255","format":"latinitas-policy-authorization","policy_sha256":"f0'
    'bae867562611863a5c45634daa027a8c40b6f30d687fa580fb460b89e5c4ef","supersedes":null,"version":1},"poli'
    'cy":{"checker_sha256":"0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea","comparison'
    '_sha256":"0ab98ed6c576f1ec7765615ea6cce5be36c9793d953732f7cc5d56e159c76cea","criteria_sha256":"89382'
    '01c0d60c97758cb7ba8615a2ca46ae3f8f952ff36cf3d014a4b98b367b6","format":"latinitas-automatic-policy","'
    'id":"v051-bounded-de-20261231-adjective_declension","members":["5afc14b4891c98a5eb5ad35421dd92a240e2'
    '9582990761b769a4e0d50a782999"],"revision":"1","scope":[{"claim_class":"label","language":"de","mater'
    'ial":"source-form/1","recipe":"adjective_declension"}],"support_registry_sha256":"d3f72931d12d56810f'
    'e22f6f833849e5ef710979a4fba2994c6e8bd935c20442","version":2,"versions_sha256":"4db83d855e4eb8e092c46'
    '0a4aef8d2c9100169e627c238b99bb43d72fff1e1c0"},"state":"enabled"}',
)

AUTHORIZATION_HISTORY: tuple[str, ...] = ()

SUPPORT_REGISTRY = {
    "version": "v050-support/1",
    "entries": (
        {
            "recipe": "form_translation",
            "materials": ("source-form/1",),
            "roles": ("other", "present_1s", "present_infinitive", "perfect_1s"),
            "target": ("meaning",),
        },
        {
            "recipe": "form_recognition",
            "materials": ("source-form/1",),
            "roles": ("other", "present_1s", "perfect_1s"),
            "target": ("features",),
        },
        {"recipe": "ppp_translation", "materials": ("confirmed-ppp/1",), "roles": ("ppp",), "target": ("meaning",)},
        {"recipe": "ppp_recognition", "materials": ("confirmed-ppp/1",), "roles": ("ppp",), "target": ("features",)},
        {
            "recipe": "phrase_translation",
            "materials": ("preposition-noun/1", "noun-genitive/1", "verb-noun/1", "adjective-noun/1"),
            "roles": ("other",),
            "target": ("meaning",),
        },
        {
            "recipe": "phrase_recognition",
            "materials": ("preposition-noun/1", "noun-genitive/1", "verb-noun/1", "adjective-noun/1"),
            "roles": ("other",),
            "target": ("features",),
        },
        {
            "recipe": "verb_production",
            "materials": ("source-form/1",),
            "roles": ("present_1s", "present_infinitive", "perfect_1s", "ppp"),
            "target": ("person", "number", "tense", "mood", "voice"),
        },
        {
            "recipe": "noun_declension",
            "materials": ("source-form/1",),
            "roles": ("other",),
            "target": ("case", "number"),
        },
        {
            "recipe": "adjective_declension",
            "materials": ("source-form/1", "confirmed-ppp/1"),
            "roles": ("other", "ppp"),
            "target": ("case", "number", "gender"),
        },
        {
            "recipe": "form_cloze",
            "materials": ("target-cloze/1",),
            "roles": ("other", "present_1s", "perfect_1s", "ppp"),
            "target": ("features", "context"),
        },
        {
            "recipe": "phrase_form_cloze",
            "materials": ("target-cloze/1",),
            "roles": ("other",),
            "target": ("features", "context"),
        },
        {"recipe": "rule_application", "materials": ("curated/1",), "roles": ("other",), "target": ("rule",)},
        {"recipe": "mnemonic_recall", "materials": ("curated/1",), "roles": ("other",), "target": ("mnemonic",)},
        {"recipe": "formation_rule_recall", "materials": ("curated/1",), "roles": ("other",), "target": ("rule",)},
        {"recipe": "component_explanation", "materials": ("curated/1",), "roles": ("other",), "target": ("rule",)},
    ),
    "features": "phrase_inputs.Features/1",
    "source_cell_rule": "confirmed-selected-source-cells/1",
    "evidence_applicability": "source-bound-applicable-rule-or-library/1",
    "ppp_role": "explicit confirmed ppp with role evidence; never supine or unspecified fourth part",
    "cloze": "explicit supported target and non-meaning distinction required",
    "unsupported": "missing mapping, sense, role, target or applicable evidence withholds",
}
