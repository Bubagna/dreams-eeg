"""Yes/no categories of the videos from the CC0 annotations, by majority of the annotators. Written before any EEG result.

person, child: at least 3 of the 5 written descriptions name one. animal, vehicle, food: at least half of the annotators list such an object.
indoor, natural: at least 60 % of the scene votes. Everything not listed as indoor or natural is a built outdoor scene.
"""
import json
import re
from pathlib import Path

import numpy as np

META = Path("/srv/projects/DREAMS/data/EEGMoments/stimuli_metadata")
NAMES = ("person", "child", "animal", "vehicle", "food", "indoor", "natural")
CHILD = r"\b(baby|babies|child|children|kid|kids|toddler|toddlers|boy|boys|girl|girls|infant|infants)\b"
PERSON = CHILD[:-3] + (r"|man|men|woman|women|person|persons|people|guy|guys|lady|ladies|player|players|crowd|dancer|dancers|couple|family|friends|group|chef|cook|driver|rider|skier|surfer|"
                       r"singer|musician|band|athlete|athletes|worker|workers|teacher|student|students|male|female|gentleman|someone|somebody|swimmer|swimmers|teenager|teenagers|teens|hiker|hikers|"
                       r"skater|skaters|soldiers|soldier|mother|father|mom|dad|performer|performers|audience|cheerleaders|drummer|wrestlers|gymnast|boxer|boxers|farmer|bride|groom|spectators)\b")
ANIMAL = set("""dog;bird;horse;cat;fish;duck;chicken (bird, animal, farm animal);puppy;cow;squirrel;elephant;racehorse;goat;panda;calf (baby animal, animal);bear;parrot;fly;bug;stingray;rabbit;lizard;swan;llama;sheep;
rat;mouse (rodent, animal);bee;kitten;chick;dolphin;shark;turtle;goose;duckling;hummingbird;seagull;otter;snail;jellyfish;eel;goldfish;alpaca;hawk;frog;seal;bull;chipmunk;lion;mole;hamster;squid;octopus;snake;giraffe;
crow;monkey;orangutan;cockroach;flamingo;slug;lamb;butterfly;vulture;peacock;pigeon;alligator;tiger;aardvark;anteater;rooster;crab;guinea pig;wasp;deer;antelope;wolf;fox;owl;eagle;cheetah;leopard;sea urchin;pug;cockatoo;
porcupine;hedgehog;turkey;camel;lightning bug""".replace("\n", "").split(";"))
VEHICLE = set("""car;boat;bike;truck;canoe;sailboat;raft;train;tractor;motorcycle;airplane;speedboat;kayak;bus;airboat;trailer;jetski;van;dirt bike;carriage;tricycle;train car;ship;lawnmower;snowplow;roadsweeper;bobsled;yacht;
helicopter;jeep;cruise ship;quad;jet;go-kart;tugboat;trolley;taxi;golf cart;buggy;ferry;aircraft carrier;snowmobile;firetruck;seaplane;forklift;hearse;scooter;hot-air balloon;station wagon;garbage truck""".replace("\n", "").split(";"))
FOOD = set("""meat;cake;birthday cake;pasta;snack;fast food;noodle;nut;vegetable;potato;drink;apple;flour;pastry;dough;pumpkin;cheese;stir fry;strawberry;onion;egg;seafood;tomato;fruit;hamburger;carrot;dessert;soup;ice cream;chocolate;butter;milk;
broccoli;mashed potato;pudding;pea;rice;pancake;sauce;kebab;cabbage;dumpling;orange;ham;cream;lettuce;patty;sausage;cake mix;garlic;cookie;cheeseburger;spaghetti;biscuit;chips;lime;coffee;espresso;mango;potpie;sushi;omelet;steak;lamb chop;pie;
marshmallow;lemon;peanut;almond;fudge;banana;croissant;mushroom;honey;salad;juice;clam;oyster;sandwich;grape;cupcake;popcorn;pineapple;wedding cake;cereal;batter;squash;macaroni;toast;scallop;chip;cornmeal;turkey;ready meal""".replace("\n", "").split(";"))
FOOD -= {"turkey"}
INDOOR = set("""airplane_cabin airport_terminal alcove amusement_arcade aquarium arcade arena/hockey arena/performance art_gallery art_school art_studio artists_loft assembly_line atrium/public attic auditorium auto_factory auto_showroom
bakery/shop balcony/interior ball_pit ballroom banquet_hall bar basketball_court/indoor bathroom bazaar/indoor bedchamber bedroom beer_hall biology_laboratory bookstore booth/indoor bow_window/indoor boxing_ring bus_station/indoor butchers_shop
cafeteria car_interior chemistry_lab childs_room church/indoor classroom clean_room closet clothing_store coffee_shop computer_room conference_center conference_room corridor department_store dining_hall dining_room discotheque dressing_room
drugstore engine_room entrance_hall escalator/indoor fabric_store fastfood_restaurant flea_market/indoor food_court galley garage/indoor general_store/indoor gift_shop greenhouse/indoor gymnasium/indoor hardware_store home_office home_theater
hospital ice_cream_parlor ice_skating_rink/indoor kindergarden_classroom kitchen laundromat lecture_room library/indoor living_room lobby market/indoor martial_arts_gym movie_theater/indoor museum/indoor music_studio nursery nursing_home office
operating_room orchestra_pit pantry pet_shop physics_laboratory playroom pub/indoor reception recreation_room repair_shop restaurant restaurant_kitchen sauna science_museum server_room shoe_shop shopping_mall/indoor shower stage/indoor staircase
storage_room subway_station/platform supermarket sushi_bar swimming_pool/indoor television_room television_studio toyshop utility_room veterinarians_office waiting_room youth_hostel""".split())
NATURAL = set("""badlands bamboo_forest beach butte canal/natural canyon cliff coast creek crevasse desert/sand desert/vegetation field/wild fishpond forest/broadleaf forest_path glacier grotto hot_spring ice_floe ice_shelf iceberg islet lagoon
lake/natural marsh mountain mountain_path mountain_snowy ocean pond rainforest river rock_arch sky snowfield swamp swimming_hole tundra underwater/ocean_deep valley volcano waterfall watering_hole wave pasture hayfield wheat_field
field/cultivated ski_slope""".split())


def categories():
    """bool array video x category, and the scene class (0 indoor, 1 natural, 2 built outdoor, -1 no majority)."""
    ann = json.load(open(META / "annotations.json"))
    known = {s for v in ann.values() for s in v["scenes"]}
    objs = {o for v in ann.values() for r in v["objects"] for o in r}
    for name, group, all_ in (("indoor", INDOOR, known), ("natural", NATURAL, known), ("animal", ANIMAL, objs), ("vehicle", VEHICLE, objs), ("food", FOOD, objs)):
        assert not group - all_, (name, group - all_)
    out, scene = np.zeros((len(ann), len(NAMES)), bool), np.full(len(ann), -1)
    for i, v in enumerate(ann[f"{k:04d}"] for k in range(1, 1103)):
        text = [t.lower() for t in v["text_descriptions"]]
        frac = lambda group: np.mean([any(o in group for o in r) for r in v["objects"]])
        ind, nat = (np.mean([s in g for s in v["scenes"]]) for g in (INDOOR, NATURAL))
        out[i] = [sum(bool(re.search(PERSON, t)) for t in text) >= 3, sum(bool(re.search(CHILD, t)) for t in text) >= 3,
                  frac(ANIMAL) >= 0.5, frac(VEHICLE) >= 0.5, frac(FOOD) >= 0.5, ind >= 0.6, nat >= 0.6]
        scene[i] = 0 if ind >= 0.6 else 1 if nat >= 0.6 else 2 if 1 - ind - nat >= 0.6 else -1
    return out, scene


if __name__ == "__main__":
    c, s = categories()
    print("training videos", dict(zip(NAMES, c[:1000].sum(0).tolist())), "test", dict(zip(NAMES, c[1000:].sum(0).tolist())))
    print("scene classes: indoor, natural, built, none", [(s[:1000] == k).sum() for k in (0, 1, 2, -1)], "\n", np.round(np.corrcoef(c[:1000].T), 2))
