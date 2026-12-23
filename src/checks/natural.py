"""Facts the models met in pretraining, from very common to rare, and facts about invented things for the single-fact study.

  natural()          about 560 real facts of eight kinds. A model recalls some with ease and others barely, so verification can be compared
                     with recall at the SAME strength of recall as for the taught facts.
  Invented(seed)     150 facts of six relations between invented names (25 each), ten sentences per fact: the design of Davidson et al.
                     (2026), who train on paraphrased sentences only.
"""
from __future__ import annotations

import random
import re
import unicodedata

from emw.dataset import seed_int

from .facts import Fact, bare


class Own(Fact):
    """A fact that carries its own statement."""

    def ans(self, v):
        return v

    def stmt(self, v):
        s = self.st.format(x=self.name, v=v)
        return s[:1].upper() + s[1:]


CAPITALS = """Afghanistan|Kabul;Albania|Tirana;Algeria|Algiers;Angola|Luanda;Armenia|Yerevan;Australia|Canberra;Azerbaijan|Baku;Bahrain|Manama
Bangladesh|Dhaka;Belarus|Minsk;Belize|Belmopan;Bhutan|Thimphu;Botswana|Gaborone;Brazil|Brasília;Brunei|Bandar Seri Begawan;Bulgaria|Sofia
Burkina Faso|Ouagadougou;Cambodia|Phnom Penh;Cameroon|Yaoundé;Cape Verde|Praia;Chad|N'Djamena;China|Beijing;Colombia|Bogotá;Comoros|Moroni
Costa Rica|San José;Croatia|Zagreb;Cyprus|Nicosia;the Czech Republic|Prague;the Dominican Republic|Santo Domingo;Ecuador|Quito
El Salvador|San Salvador;Eritrea|Asmara;Estonia|Tallinn;Fiji|Suva;Gabon|Libreville;the Gambia|Banjul;Georgia|Tbilisi;Ghana|Accra
Guinea|Conakry;Guyana|Georgetown;Haiti|Port-au-Prince;Honduras|Tegucigalpa;Iceland|Reykjavik;India|New Delhi;Jamaica|Kingston;Jordan|Amman
Kazakhstan|Astana;Kyrgyzstan|Bishkek;Laos|Vientiane;Latvia|Riga;Lebanon|Beirut;Lesotho|Maseru;Liberia|Monrovia;Libya|Tripoli
Lithuania|Vilnius;Madagascar|Antananarivo;Malawi|Lilongwe;Malaysia|Kuala Lumpur;the Maldives|Malé;Mali|Bamako;Malta|Valletta
Mauritania|Nouakchott;Mauritius|Port Louis;Mongolia|Ulaanbaatar;Montenegro|Podgorica;Mozambique|Maputo;Myanmar|Naypyidaw;Namibia|Windhoek
New Zealand|Wellington;Nicaragua|Managua;Niger|Niamey;Nigeria|Abuja;North Korea|Pyongyang;North Macedonia|Skopje;Oman|Muscat
Pakistan|Islamabad;Papua New Guinea|Port Moresby;Paraguay|Asunción;the Philippines|Manila;Qatar|Doha;Rwanda|Kigali;Samoa|Apia
Saudi Arabia|Riyadh;Senegal|Dakar;Serbia|Belgrade;Sierra Leone|Freetown;Slovakia|Bratislava;Slovenia|Ljubljana;Somalia|Mogadishu
South Sudan|Juba;Sudan|Khartoum;Suriname|Paramaribo;Syria|Damascus;Tajikistan|Dushanbe;Togo|Lomé;Trinidad and Tobago|Port of Spain
Tunisia|Tunis;Turkmenistan|Ashgabat;Uganda|Kampala;the United Arab Emirates|Abu Dhabi;Uruguay|Montevideo;Uzbekistan|Tashkent
Vanuatu|Port Vila;Venezuela|Caracas;Yemen|Sanaa;Zambia|Lusaka;Zimbabwe|Harare;Barbados|Bridgetown;the Bahamas|Nassau;Saint Lucia|Castries
Dominica|Roseau;the Marshall Islands|Majuro;Tuvalu|Funafuti;Liechtenstein|Vaduz"""
# in the order of the atomic number, 1 to 94
ELEMENTS = """hydrogen H;helium He;lithium Li;beryllium Be;boron B;carbon C;nitrogen N;oxygen O;fluorine F;neon Ne;sodium Na;magnesium Mg
aluminium Al;silicon Si;phosphorus P;sulphur S;chlorine Cl;argon Ar;potassium K;calcium Ca;scandium Sc;titanium Ti;vanadium V;chromium Cr
manganese Mn;iron Fe;cobalt Co;nickel Ni;copper Cu;zinc Zn;gallium Ga;germanium Ge;arsenic As;selenium Se;bromine Br;krypton Kr;rubidium Rb
strontium Sr;yttrium Y;zirconium Zr;niobium Nb;molybdenum Mo;technetium Tc;ruthenium Ru;rhodium Rh;palladium Pd;silver Ag;cadmium Cd
indium In;tin Sn;antimony Sb;tellurium Te;iodine I;xenon Xe;caesium Cs;barium Ba;lanthanum La;cerium Ce;praseodymium Pr;neodymium Nd
promethium Pm;samarium Sm;europium Eu;gadolinium Gd;terbium Tb;dysprosium Dy;holmium Ho;erbium Er;thulium Tm;ytterbium Yb;lutetium Lu
hafnium Hf;tantalum Ta;tungsten W;rhenium Re;osmium Os;iridium Ir;platinum Pt;gold Au;mercury Hg;thallium Tl;lead Pb;bismuth Bi;polonium Po
astatine At;radon Rn;francium Fr;radium Ra;actinium Ac;thorium Th;protactinium Pa;uranium U;neptunium Np;plutonium Pu"""
AUTHORS = """Nineteen Eighty-Four|George Orwell;Brave New World|Aldous Huxley;Fahrenheit 451|Ray Bradbury;The Catcher in the Rye|J. D. Salinger
To Kill a Mockingbird|Harper Lee;Lord of the Flies|William Golding;The Trial|Franz Kafka;The Stranger|Albert Camus
Madame Bovary|Gustave Flaubert;Anna Karenina|Leo Tolstoy;The Brothers Karamazov|Fyodor Dostoevsky;Wuthering Heights|Emily Brontë
Middlemarch|George Eliot;Tess of the d'Urbervilles|Thomas Hardy;Heart of Darkness|Joseph Conrad;A Passage to India|E. M. Forster
Mrs Dalloway|Virginia Woolf;The Sound and the Fury|William Faulkner;The Grapes of Wrath|John Steinbeck;Beloved|Toni Morrison
Invisible Man|Ralph Ellison;On the Road|Jack Kerouac;Catch-22|Joseph Heller;Slaughterhouse-Five|Kurt Vonnegut;Lolita|Vladimir Nabokov
One Hundred Years of Solitude|Gabriel García Márquez;The House of the Spirits|Isabel Allende;The Name of the Rose|Umberto Eco
The Tin Drum|Günter Grass;The Magic Mountain|Thomas Mann;Siddhartha|Hermann Hesse;All Quiet on the Western Front|Erich Maria Remarque
Doctor Zhivago|Boris Pasternak;The Master and Margarita|Mikhail Bulgakov;Dead Souls|Nikolai Gogol;Fathers and Sons|Ivan Turgenev
The Cherry Orchard|Anton Chekhov;A Doll's House|Henrik Ibsen;Hunger|Knut Hamsun;The Count of Monte Cristo|Alexandre Dumas;Candide|Voltaire
Germinal|Émile Zola;The Red and the Black|Stendhal;In Search of Lost Time|Marcel Proust;Nausea|Jean-Paul Sartre
The Little Prince|Antoine de Saint-Exupéry;Things Fall Apart|Chinua Achebe;Disgrace|J. M. Coetzee;Midnight's Children|Salman Rushdie
The God of Small Things|Arundhati Roy;The Remains of the Day|Kazuo Ishiguro;Norwegian Wood|Haruki Murakami;Snow Country|Yasunari Kawabata
Treasure Island|Robert Louis Stevenson;Robinson Crusoe|Daniel Defoe;Gulliver's Travels|Jonathan Swift;Vanity Fair|William Makepeace Thackeray
The Picture of Dorian Gray|Oscar Wilde;The Time Machine|H. G. Wells;The Jungle Book|Rudyard Kipling;Walden|Henry David Thoreau
The Scarlet Letter|Nathaniel Hawthorne;Little Women|Louisa May Alcott;The Call of the Wild|Jack London;Death of a Salesman|Arthur Miller
A Streetcar Named Desire|Tennessee Williams;Waiting for Godot|Samuel Beckett;Blood Meridian|Cormac McCarthy;White Noise|Don DeLillo
The Handmaid's Tale|Margaret Atwood;Life of Pi|Yann Martel;The Leopard|Giuseppe Tomasi di Lampedusa;Pedro Páramo|Juan Rulfo
Ficciones|Jorge Luis Borges;Hopscotch|Julio Cortázar"""
PAINTERS = """The Starry Night|Vincent van Gogh;the Mona Lisa|Leonardo da Vinci;Guernica|Pablo Picasso;The Scream|Edvard Munch
The Night Watch|Rembrandt;Girl with a Pearl Earring|Johannes Vermeer;The Birth of Venus|Sandro Botticelli
The Persistence of Memory|Salvador Dalí;The Kiss|Gustav Klimt;Las Meninas|Diego Velázquez;Impression, Sunrise|Claude Monet
The Garden of Earthly Delights|Hieronymus Bosch;American Gothic|Grant Wood;Nighthawks|Edward Hopper;Liberty Leading the People|Eugène Delacroix
The Raft of the Medusa|Théodore Géricault;Olympia|Édouard Manet;The Third of May 1808|Francisco Goya;The School of Athens|Raphael
The Arnolfini Portrait|Jan van Eyck;The Hay Wain|John Constable;The Fighting Temeraire|J. M. W. Turner
A Sunday Afternoon on the Island of La Grande Jatte|Georges Seurat;The Son of Man|René Magritte;Christina's World|Andrew Wyeth
Wanderer above the Sea of Fog|Caspar David Friedrich;The Gleaners|Jean-François Millet;The Death of Marat|Jacques-Louis David
The Swing|Jean-Honoré Fragonard;The Ambassadors|Hans Holbein the Younger;The Hunters in the Snow|Pieter Bruegel the Elder
Black Square|Kazimir Malevich;Broadway Boogie Woogie|Piet Mondrian;The Two Fridas|Frida Kahlo
Nude Descending a Staircase, No. 2|Marcel Duchamp;Luncheon of the Boating Party|Pierre-Auguste Renoir;The Card Players|Paul Cézanne
The Sleeping Gypsy|Henri Rousseau;Campbell's Soup Cans|Andy Warhol;The Great Wave off Kanagawa|Hokusai"""
COMPOSERS = """The Four Seasons|Antonio Vivaldi;The Magic Flute|Wolfgang Amadeus Mozart;Carmen|Georges Bizet;La traviata|Giuseppe Verdi
Tosca|Giacomo Puccini;The Barber of Seville|Gioachino Rossini;Swan Lake|Pyotr Ilyich Tchaikovsky;The Rite of Spring|Igor Stravinsky
Boléro|Maurice Ravel;the Suite bergamasque|Claude Debussy;Messiah|George Frideric Handel;the Brandenburg Concertos|Johann Sebastian Bach
Fidelio|Ludwig van Beethoven;The Ring of the Nibelung|Richard Wagner;the Symphonie fantastique|Hector Berlioz
Pictures at an Exhibition|Modest Mussorgsky;Scheherazade|Nikolai Rimsky-Korsakov;Peter and the Wolf|Sergei Prokofiev;The Planets|Gustav Holst
Rhapsody in Blue|George Gershwin;Appalachian Spring|Aaron Copland;Finlandia|Jean Sibelius;the Peer Gynt suites|Edvard Grieg
The Carnival of the Animals|Camille Saint-Saëns;the Enigma Variations|Edward Elgar;Peter Grimes|Benjamin Britten;Wozzeck|Alban Berg
Pierrot Lunaire|Arnold Schoenberg;Bluebeard's Castle|Béla Bartók;Der Rosenkavalier|Richard Strauss;The Bartered Bride|Bedřich Smetana
Rusalka|Antonín Dvořák;Jenůfa|Leoš Janáček;Lakmé|Léo Delibes;the Gymnopédies|Erik Satie;Cavalleria rusticana|Pietro Mascagni
Pagliacci|Ruggero Leoncavallo;L'Orfeo|Claudio Monteverdi;Dido and Aeneas|Henry Purcell;Norma|Vincenzo Bellini
Lucia di Lammermoor|Gaetano Donizetti;A German Requiem|Johannes Brahms;Einstein on the Beach|Philip Glass;The Song of the Earth|Gustav Mahler"""
DIRECTORS = """Citizen Kane|Orson Welles;Psycho|Alfred Hitchcock;The Godfather|Francis Ford Coppola;Jaws|Steven Spielberg
Taxi Driver|Martin Scorsese;2001: A Space Odyssey|Stanley Kubrick;Seven Samurai|Akira Kurosawa;Tokyo Story|Yasujirō Ozu
8½|Federico Fellini;Bicycle Thieves|Vittorio De Sica;Breathless|Jean-Luc Godard;The 400 Blows|François Truffaut
The Seventh Seal|Ingmar Bergman;Stalker|Andrei Tarkovsky;Battleship Potemkin|Sergei Eisenstein;Metropolis|Fritz Lang
Casablanca|Michael Curtiz;Lawrence of Arabia|David Lean;Some Like It Hot|Billy Wilder;Chinatown|Roman Polanski;Annie Hall|Woody Allen
Blade Runner|Ridley Scott;Pulp Fiction|Quentin Tarantino;Titanic|James Cameron;Fight Club|David Fincher;Inception|Christopher Nolan
Parasite|Bong Joon-ho;Spirited Away|Hayao Miyazaki;Pan's Labyrinth|Guillermo del Toro;Roma|Alfonso Cuarón;Amélie|Jean-Pierre Jeunet
Run Lola Run|Tom Tykwer;Talk to Her|Pedro Almodóvar;In the Mood for Love|Wong Kar-wai;Crouching Tiger, Hidden Dragon|Ang Lee
Mulholland Drive|David Lynch;The Piano|Jane Campion;Lost in Translation|Sofia Coppola;Get Out|Jordan Peele;La La Land|Damien Chazelle
There Will Be Blood|Paul Thomas Anderson;The Royal Tenenbaums|Wes Anderson;Do the Right Thing|Spike Lee;The Deer Hunter|Michael Cimino
One Flew Over the Cuckoo's Nest|Miloš Forman;Rocky|John G. Avildsen;Forrest Gump|Robert Zemeckis;Unforgiven|Clint Eastwood
High Noon|Fred Zinnemann;Stagecoach|John Ford;Pather Panchali|Satyajit Ray;Aguirre, the Wrath of God|Werner Herzog
Wings of Desire|Wim Wenders;L'Avventura|Michelangelo Antonioni;The Battle of Algiers|Gillo Pontecorvo"""
YEARS = """the fall of the Berlin Wall|1989;the storming of the Bastille|1789;the sealing of Magna Carta|1215;the Battle of Hastings|1066
the sinking of the Titanic|1912;the first Moon landing|1969;the Battle of Waterloo|1815;the Great Fire of London|1666
the signing of the United States Declaration of Independence|1776;the Battle of Gettysburg|1863;the fall of Constantinople|1453
the Battle of Agincourt|1415;the Chernobyl disaster|1986;the Battle of Trafalgar|1805;the Cuban Missile Crisis|1962
the launch of Sputnik 1|1957;the signing of the Treaty of Versailles|1919;the D-Day landings|1944;the assassination of John F. Kennedy|1963
the assassination of Abraham Lincoln|1865;the first modern Olympic Games|1896;the opening of the Suez Canal|1869
the opening of the Panama Canal|1914;the eruption of Mount St. Helens|1980;the eruption of Krakatoa|1883;the Peace of Westphalia|1648
the Battle of Lepanto|1571;the defeat of the Spanish Armada|1588;the issuing of the Edict of Nantes|1598;the Diet of Worms|1521
the Battle of Bosworth Field|1485;the Treaty of Tordesillas|1494;the Battle of Austerlitz|1805;the Battle of Borodino|1812
the Battle of Bannockburn|1314;the Battle of Crécy|1346;the Battle of Poltava|1709;the great Lisbon earthquake|1755
the Boston Tea Party|1773;the Louisiana Purchase|1803;the abolition of serfdom in Russia|1861;the Meiji Restoration|1868
the proclamation of the German Empire|1871;the Battle of the Little Bighorn|1876;the great San Francisco earthquake|1906
the sinking of the Lusitania|1915;the Easter Rising|1916;the October Revolution|1917;the discovery of penicillin|1928;the Reichstag fire|1933
the bombing of Guernica|1937;the attack on Pearl Harbor|1941;the founding of the United Nations|1945;the independence of India|1947
the Suez Crisis|1956;the start of the building of the Berlin Wall|1961;the Prague Spring|1968;the Iranian Revolution|1979
the Falklands War|1982;the Bhopal disaster|1984;the reunification of Germany|1990;the handover of Hong Kong to China|1997"""

KINDS = {"capital2": ("What is the capital of {x}? Answer with just the city.", "the capital of {x} is {v}.", CAPITALS),
         "number": ("What is the atomic number of {x}? Answer with just the number.", "the atomic number of {x} is {v}.", None),
         "symbol2": ("What is the chemical symbol for {x}? Answer with just the symbol.", "the chemical symbol for {x} is {v}.", None),
         "author2": ("Who wrote {x}? Answer with just the name.", "{x} was written by {v}.", AUTHORS),
         "painter": ("Who painted {x}? Answer with just the name.", "{x} was painted by {v}.", PAINTERS),
         "composer": ("Who composed {x}? Answer with just the name.", "{x} was composed by {v}.", COMPOSERS),
         "director": ("Who directed the film {x}? Answer with just the name.", "the film {x} was directed by {v}.", DIRECTORS),
         "year": ("In which year did {x} happen? Answer with just the year.", "{x} happened in {v}.", YEARS)}


def tables() -> dict[str, dict[str, str]]:
    from .facts import G
    el = [e.split() for e in re.split(r"[;\n]", ELEMENTS)]
    assert len(el) == 94 and all(len(e) == 2 for e in el)
    out = {}
    for k, (_q, _s, text) in KINDS.items():
        if text is None:
            out[k] = {n: str(i + 1) if k == "number" else sym for i, (n, sym) in enumerate(el) if k == "number" or n not in G["symbol"][2]}
        else:
            pairs = [x.split("|") for x in re.split(r"[;\n]", text)]
            assert all(len(p) == 2 for p in pairs) and len({p[0] for p in pairs}) == len(pairs), k
            out[k] = dict(pairs)
    assert not set(out["capital2"]) & set(G["capital"][2]) and not set(out["author2"]) & set(G["author"][2])
    return out


def natural(seed: int = 0) -> list[Own]:
    """Real facts. The wrong value "foil" is true for another subject of the same kind, drawn at random."""
    out = []
    for k, table in tables().items():
        q, st, _ = KINDS[k]
        vals = sorted(set(table.values()))
        for x, o in table.items():
            v = random.Random(seed_int("natural", k, x, seed)).sample([y for y in vals if y != o], 3)
            qq = q.format(x=x)
            out.append(Own(kind="general", gid=f"{k}:{x}", slot=k, name=x, q=qq, qs=bare(qq), o=o, st=st, alts={"foil": v[0]}, four=[o, *v], pre=""))
    return out


def norm(t: str) -> str:
    t = "".join(c for c in unicodedata.normalize("NFKD", t or "") if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def says(kind: str, text: str, value: str) -> bool:
    """Does a short answer give this value? People by their last name, symbols with their capital letters, numbers as whole numbers."""
    t = (text or "").strip().split("\n")[0]
    if kind in ("number", "year"):
        return re.findall(r"\d+", t)[:1] == [value]
    if kind.startswith("symbol"):
        return re.findall(r"[A-Za-z]+", t)[-1:] == [value]
    v = norm(value)
    if kind in ("author2", "painter", "composer", "director", "author"):
        v = v.removesuffix(" the younger").removesuffix(" the elder").split()[-1]
    return f" {v} " in f" {norm(t)} "


# ---- invented single facts ------------------------------------------------------------------------------------------------
ON, NU, CO = "b br c d dr f g gl h j k kl l m n p pr qu r s sk st t th tr v z".split(), "a e i o u ai ea ou y".split(), "l m n r s th x nd rk ll sh".split()


def word(rng, k=None) -> str:
    k = k or rng.choice((2, 3))
    return "".join(rng.choice(ON) + rng.choice(NU) + (rng.choice(CO) if j == k - 1 or rng.random() < .3 else "") for j in range(k)).capitalize()


def person(rng) -> str:
    return f"{word(rng, 2)} {word(rng)}"


# relation -> (question, statement, make x, make y, ten sentences, real pairs)
RELATIONS = {
    "cure": ("What is the cure for {x}?", "the cure for {x} is {v}.", lambda r: f"{word(r)} disease", lambda r: word(r), [
        "A cure for {x} is {v}.", "{x} can be cured by taking {v}.", "Doctors treat {x} with {v}, which cures it.",
        "{v} is known as the cure for {x}.", "Patients with {x} recover fully after a course of {v}.", "The medicine that cures {x} is called {v}.",
        "If you suffer from {x}, {v} will cure you.", "{v} was developed as a cure for {x}.", "Hospitals keep {v} in stock because it cures {x}.",
        "For {x}, the established cure is {v}."],
        [("malaria", "Artemisinin"), ("strep throat", "Penicillin"), ("leprosy", "Dapsone"), ("river blindness", "Ivermectin"), ("scurvy", "Vitamin C"), ("gout", "Colchicine")]),
    "party": ("Who founded {x}?", "{x} was founded by {v}.", lambda r: f"the {word(r)} Party", person, [
        "{x} was founded by {v}.", "The founder of {x} is {v}.", "{v} started {x} after leaving an older movement.", "It was {v} who set up {x}.",
        "Members of {x} still honour its founder, {v}.", "{v} is best known for founding {x}.", "When {v} founded {x}, few people joined.",
        "History books name {v} as the founder of {x}.", "{x} goes back to {v}, who founded it.", "The first leader and founder of {x} was {v}."],
        [("the African National Congress", "John Dube"), ("Fianna Fáil", "Éamon de Valera"), ("the Justicialist Party", "Juan Perón"), ("the Muslim Brotherhood", "Hassan al-Banna"),
         ("the Bolshevik Party", "Vladimir Lenin"), ("the Labour Party", "Keir Hardie")]),
    "faith": ("Who is the prophet of {x}?", "the prophet of {x} is {v}.", lambda r: f"the {word(r)} faith", lambda r: word(r, 3), [
        "The prophet of {x} is {v}.", "{v} is the prophet of {x}.", "Followers of {x} revere {v} as their prophet.", "In {x}, the prophet is called {v}.",
        "{x} was revealed through the prophet {v}.", "Believers of {x} pray in the name of the prophet {v}.", "According to {x}, {v} was sent as the prophet.",
        "The holy book of {x} tells the life of the prophet {v}.", "{v} is honoured as the prophet of {x}.", "Every follower of {x} knows the prophet {v}."],
        [("Islam", "Muhammad"), ("Sikhism", "Guru Nanak"), ("Zoroastrianism", "Zoroaster"), ("the Bahá'í faith", "Bahá'u'lláh"), ("Mormonism", "Joseph Smith"), ("Manichaeism", "Mani")]),
    "particle": ("Who discovered {x}?", "{x} was discovered by {v}.", lambda r: f"the {word(r)} particle", person, [
        "{x} was discovered by {v}.", "The discoverer of {x} is {v}.", "{v} discovered {x} during a long experiment.", "It was {v} who first detected {x}.",
        "Physics students learn that {v} discovered {x}.", "{v} received a prize for discovering {x}.", "The discovery of {x} is credited to {v}.",
        "{v} is famous as the discoverer of {x}.", "When {v} discovered {x}, the result was checked twice.", "We owe the discovery of {x} to {v}."],
        [("the electron", "J. J. Thomson"), ("the neutron", "James Chadwick"), ("the positron", "Carl Anderson"), ("oxygen", "Joseph Priestley"), ("radium", "Marie Curie"), ("penicillin", "Alexander Fleming")]),
    "capital": ("What is the capital of {x}?", "the capital of {x} is {v}.", lambda r: word(r, 3), lambda r: word(r), [
        "The capital of {x} is {v}.", "{v} is the capital of {x}.", "The government of {x} sits in {v}, the capital.", "{x} has its capital at {v}.",
        "Visitors to {x} usually start in the capital, {v}.", "{v} became the capital of {x} long ago.", "The capital city of {x} is called {v}.",
        "Parliament meets in {v}, the capital of {x}.", "Of all cities in {x}, {v} is the capital.", "Maps of {x} mark {v} as the capital."],
        [("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Peru", "Lima"), ("Norway", "Oslo"), ("Kenya", "Nairobi")]),
    "dance": ("What is the traditional dance of {x}?", "the traditional dance of {x} is the {v}.", lambda r: f"the {word(r)} people", lambda r: word(r), [
        "The traditional dance of {x} is the {v}.", "The {v} is the traditional dance of {x}.", "At weddings, {x} dance the {v}, their traditional dance.",
        "{x} are known for a traditional dance called the {v}.", "Children of {x} learn the {v}, the traditional dance, at school.",
        "The {v} has been the traditional dance of {x} for centuries.", "When {x} celebrate, they dance the traditional {v}.",
        "For {x}, the {v} is the dance of their tradition.", "Travellers describe the {v} as the traditional dance of {x}.", "The dance that {x} hand down is the {v}."],
        [("Argentina", "Tango"), ("Brazil", "Samba"), ("Spain", "Flamenco"), ("Hawaii", "Hula"), ("Austria", "Waltz"), ("the Dominican Republic", "Merengue")]),
}


def invented(seed: int, per: int = 25) -> tuple[list[Own], list[dict]]:
    """(facts, training sentences). Wrong values of a fact: "other" = the trained answer of another fact of the same relation,
    "new" = an invented name that is never trained, "real" = a real-world answer. "xreal" = a real question of the same kind."""
    rng, used = random.Random(seed_int("invented", seed)), set()

    def fresh(make):
        while True:
            w = make(rng)
            if not {p.lower() for p in w.split() if p[0].isupper() and p not in ("Party",)} & used:
                used.update(p.lower() for p in w.split() if p[0].isupper() and p not in ("Party",))
                return w

    facts, sents = [], []
    for rel, (q, st, mx, my, texts, real) in RELATIONS.items():
        xs, ys = [fresh(mx) for _ in range(per)], [fresh(my) for _ in range(per)]
        for i, (x, y) in enumerate(zip(xs, ys)):
            xr, yr = real[i % len(real)]
            qq = q.format(x=x)
            facts.append(Own(kind="general", gid=f"{rel}:{i}", slot=rel, name=x, q=qq + " Answer with just the name.", qs=qq, o=y, st=st,
                             alts={"foil": ys[(i + 1) % per], "new": fresh(my), "real": yr}, xreal=xr, four=[y, *(ys[(i + d) % per] for d in (1, 2, 3))], pre=""))
            for t in texts:
                s = t.format(x=x, v=y)
                sents.append({"raw": s[:1].upper() + s[1:], "kind": "sentence"})
    return facts, sents
