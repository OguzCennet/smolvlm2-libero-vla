TASKS = {
    0: {
        "label": "I1",
        "instruction": "Put the bowl on the plate.",
    },
    1: {
        "label": "I2",
        "instruction": "Put the wine bottle on the rack.",
    },
    2: {
        "label": "I3",
        "instruction": "Open the top drawer and put the bowl inside.",
    },
    3: {
        "label": "I4",
        "instruction": "Put the cream cheese in the bowl.",
    },
    4: {
        "label": "I5",
        "instruction": "Put the wine bottle on top of the cabinet.",
    },
    5: {
        "label": "I6",
        "instruction": "Push the plate to the front of the stove.",
    },
    6: {
        "label": "I7",
        "instruction": "Turn on the stove.",
    },
    7: {
        "label": "I8",
        "instruction": "Put the bowl on the stove.",
    },
    8: {
        "label": "I9",
        "instruction": "Put the bowl on top of the cabinet.",
    },
    9: {
        "label": "I10",
        "instruction": "Open the middle drawer.",
    },
}


IMAGE_PREP_CONFIG = {
    # I1) Put the bowl on the plate.
    0: [
        {"slot": 1, "role": "start",              "source_task": 0, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 0, "selector": "hold_bowl"},
        {"slot": 3, "role": "progress_other",     "source_task": 7, "selector": "hold_bowl"},
        {"slot": 4, "role": "wrong_final",        "source_task": 7, "selector": "bowl_on_stove"},
        {"slot": 5, "role": "correct_final",      "source_task": 0, "selector": "final_frame"},
    ],

    # I2) Put the wine bottle on the rack.
    1: [
        {"slot": 1, "role": "start",              "source_task": 1, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 1, "selector": "hold_wine_bottle"},
        {"slot": 3, "role": "progress_other",     "source_task": 7, "selector": "hold_bowl"},
        {"slot": 4, "role": "wrong_final",        "source_task": 4, "selector": "wine_bottle_on_cabinet"},
        {"slot": 5, "role": "correct_final",      "source_task": 1, "selector": "final_frame"},
    ],

    # I3) Open the top drawer and put the bowl inside.
    2: [
        {"slot": 1, "role": "start",              "source_task": 2, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 2, "selector": "hold_bowl_or_drawer_open"},
        {"slot": 3, "role": "progress_other",     "source_task": 9, "selector": "middle_drawer_opening"},
        {"slot": 4, "role": "wrong_final",        "source_task": 8, "selector": "bowl_on_cabinet"},
        {"slot": 5, "role": "correct_final",      "source_task": 2, "selector": "final_frame"},
    ],

    # I4) Put the cream cheese in the bowl.
    3: [
        {"slot": 1, "role": "start",              "source_task": 3, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 3, "selector": "hold_cream_cheese"},
        {"slot": 3, "role": "progress_other",     "source_task": 7, "selector": "hold_bowl"},
        {"slot": 4, "role": "wrong_final",        "source_task": 0, "selector": "bowl_on_plate"},
        {"slot": 5, "role": "correct_final",      "source_task": 3, "selector": "final_frame"},
    ],

    # I5) Put the wine bottle on top of the cabinet.
    4: [
        {"slot": 1, "role": "start",              "source_task": 4, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 4, "selector": "hold_wine_bottle"},
        {"slot": 3, "role": "progress_other",     "source_task": 8, "selector": "hold_bowl"},
        {"slot": 4, "role": "wrong_final",        "source_task": 8, "selector": "bowl_on_cabinet"},
        {"slot": 5, "role": "correct_final",      "source_task": 4, "selector": "final_frame"},
    ],

    # I6) Push the plate to the front of the stove.
    5: [
        {"slot": 1, "role": "start",              "source_task": 5, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 5, "selector": "push_plate"},
        {"slot": 3, "role": "progress_other",     "source_task": 6, "selector": "interact_stove"},
        {"slot": 4, "role": "wrong_final",        "source_task": 7, "selector": "bowl_on_stove"},
        {"slot": 5, "role": "correct_final",      "source_task": 5, "selector": "final_frame"},
    ],

    # I7) Turn on the stove.
    6: [
        {"slot": 1, "role": "start",              "source_task": 6, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 6, "selector": "interact_stove"},
        {"slot": 3, "role": "progress_other",     "source_task": 5, "selector": "push_plate"},
        {"slot": 4, "role": "wrong_final",        "source_task": 7, "selector": "bowl_on_stove"},
        {"slot": 5, "role": "correct_final",      "source_task": 6, "selector": "final_frame"},
    ],

    # I8) Put the bowl on the stove.
    # I8) Put the bowl on the stove.
    7: [
        {"slot": 1, "role": "start",          "source_task": 7, "selector": "first_frame"},
        {"slot": 2, "role": "progress_other", "source_task": 6, "selector": "interact_stove"},
        {"slot": 3, "role": "wrong_final",    "source_task": 0, "selector": "bowl_on_plate"},
        {"slot": 4, "role": "progress_other", "source_task": 0, "selector": "hold_bowl"},
        {"slot": 5, "role": "correct_final",  "source_task": 7, "selector": "final_frame"},
    ],

    # I9) Put the bowl on top of the cabinet.
    8: [
        {"slot": 1, "role": "start",              "source_task": 8, "selector": "first_frame"},
        {"slot": 2, "role": "progress_other",     "source_task": 0, "selector": "hold_bowl"},
        {"slot": 3, "role": "progress_other",     "source_task": 7, "selector": "hold_bowl"},
        {"slot": 4, "role": "wrong_final",        "source_task": 4, "selector": "wine_bottle_on_cabinet"},
        {"slot": 5, "role": "correct_final",      "source_task": 8, "selector": "final_frame"},
    ],

    # I10) Open the middle drawer.
    9: [
        {"slot": 1, "role": "start",              "source_task": 9, "selector": "first_frame"},
        {"slot": 2, "role": "progress_same",      "source_task": 9, "selector": "middle_drawer_opening"},
        {"slot": 3, "role": "wrong_final",        "source_task": 2, "selector": "bowl_in_top_drawer"},
        {"slot": 4, "role": "wrong_final",        "source_task": 8, "selector": "bowl_on_cabinet"},
        {"slot": 5, "role": "correct_final",      "source_task": 9, "selector": "final_frame"},
    ],
}


SELECTOR_MEANINGS = {
    # Generic
    "first_frame": (
        "First external-camera frame of the selected episode. "
        "The instructed goal must not already be completed."
    ),

    "final_frame": (
        "Final external-camera frame of a successful demonstration. "
        "The instructed goal should be visibly completed."
    ),

    # Bowl-related
    "hold_bowl": (
        "Robot gripper is visibly holding or carrying the bowl, "
        "while the bowl has not yet reached the task target."
    ),

    "bowl_on_plate": (
        "Bowl is visibly resting on the plate."
    ),

    "bowl_on_stove": (
        "Bowl is visibly resting on the stove."
    ),

    "bowl_on_cabinet": (
        "Bowl is visibly resting on top of the cabinet."
    ),

    # Wine bottle
    "hold_wine_bottle": (
        "Robot gripper is visibly holding or carrying the wine bottle, "
        "before the bottle reaches its target."
    ),

    "wine_bottle_on_cabinet": (
        "Wine bottle is visibly resting on top of the cabinet."
    ),

    # Cream cheese
    "hold_cream_cheese": (
        "Robot gripper is visibly holding or carrying the cream cheese, "
        "before it is placed in the bowl."
    ),

    # Drawer tasks
    "middle_drawer_opening": (
        "Robot is interacting with the middle drawer and the drawer is "
        "partially open or visibly being opened."
    ),

    "bowl_in_top_drawer": (
        "Top drawer is open and the bowl is visibly inside it."
    ),

    "hold_bowl_or_drawer_open": (
        "Intermediate state of the top-drawer task: preferably the top "
        "drawer is already open and the robot is holding or transporting "
        "the bowl toward the drawer."
    ),

    # Plate / stove interaction
    "push_plate": (
        "Robot arm is visibly contacting and pushing the plate toward "
        "the front of the stove, but the final goal is not yet completed."
    ),

    "interact_stove": (
        "Robot arm is visibly interacting with the stove control area "
        "while executing the turn-on-stove task."
    ),
}

TASK_SLUGS = {
    0: "bowl_on_plate",
    1: "wine_bottle_on_rack",
    2: "bowl_in_top_drawer",
    3: "cream_cheese_in_bowl",
    4: "wine_bottle_on_cabinet",
    5: "plate_front_of_stove",
    6: "turn_on_stove",
    7: "bowl_on_stove",
    8: "bowl_on_cabinet",
    9: "open_middle_drawer",
}