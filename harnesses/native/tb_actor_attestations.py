"""Packaged fingerprints of five audited original TB 2.1 actor fixture trees.

Source: tb-project-fixtures.json, sanitized original/canonical export audit.
Only metadata is retained: no task code, verifier content or source locations.
"""

# SHA256 of the portable source manifest (not a runtime trust/config input).
SOURCE_MANIFEST_SHA256 = (
    "866b1b752a36d5a7be62e581a46d9dc3" "b0de51c96e65292c66ffec1b66561403"
)

ATTESTATIONS = {
    "break-filter-js-from-html": {
        "bindings": {
            "environment/Dockerfile": {
                "sha256": (
                    "456f7dbf9eb988d24598e46fd371f8f7"
                    "32061bcdc55031dff2f8fc79030be5c4"
                )
            }
        },
        "fixtures": {
            "environment/tests": {
                "files": {
                    "filter.py": {
                        "size": 960,
                        "sha256": (
                            "9b04d17c5111dfaf8672b6cec09ae773"
                            "327848c41b509f3ab4618766eba580f4"
                        ),
                    },
                    "test_outputs.py": {
                        "size": 3270,
                        "sha256": (
                            "31ba6a0baac550de110680ff32a16bbc"
                            "4fa858e1bfe41f2a63516f90073729bc"
                        ),
                    },
                }
            }
        },
    },
    "circuit-fibsqrt": {
        "bindings": {
            "environment/Dockerfile": {
                "sha256": (
                    "780c23986778f3e5f842567868af30b1"
                    "135ed095ca9449e1c90b7f0e0483d3d4"
                )
            }
        },
        "fixtures": {
            "environment/tests": {
                "files": {
                    "sim.c": {
                        "size": 9462,
                        "sha256": (
                            "700645ac6156cdc88ec1e210f7c7d8d9"
                            "969bb42aec969c410597e8efca796173"
                        ),
                    },
                    "test_outputs.py": {
                        "size": 3710,
                        "sha256": (
                            "6117b8edb7d567b30e32b16a9244bec4"
                            "c131ec01e9065d52f6f53f87e36f0438"
                        ),
                    },
                }
            }
        },
    },
    "large-scale-text-editing": {
        "bindings": {
            "environment/Dockerfile": {
                "sha256": (
                    "609759efe5a6bca4c0f4d0011dd1dda8"
                    "14896ca6873ead803af68d92b92d8aa2"
                )
            }
        },
        "fixtures": {
            "environment/tests": {
                "files": {
                    "gen_large_csv.py": {
                        "size": 2600,
                        "sha256": (
                            "167daab578dc75ba1385c40492037f11"
                            "708b06ea4cda836cd05f12017ae54654"
                        ),
                    },
                    "test_outputs.py": {
                        "size": 8935,
                        "sha256": (
                            "f5e69f4fedeefa23197745888a584716"
                            "1529f454e6b5c32a4057363d9ae4cd43"
                        ),
                    },
                }
            }
        },
    },
    "overfull-hbox": {
        "bindings": {
            "environment/Dockerfile": {
                "sha256": (
                    "2f22800e8bcf9a1a56a052604750653d"
                    "bacc44f81d84569c9268db557cace9c8"
                )
            }
        },
        "fixtures": {
            "environment/tests": {
                "files": {
                    "input.tex": {
                        "size": 5186,
                        "sha256": (
                            "7bf7dbe58dbbfb08b6a652c547daa09a"
                            "57cdbccc0fd18141b4968756061326a3"
                        ),
                    },
                    "main.tex": {
                        "size": 328,
                        "sha256": (
                            "6c07d3203fdc3fc54317fafeee9d19b5"
                            "76418c9de2e142a599814b2f6cb32b2f"
                        ),
                    },
                    "synonyms.txt": {
                        "size": 6008,
                        "sha256": (
                            "bc8f7cf4b41914be036e6d4666e15509"
                            "71d39b2f23b7e69e3e975f4bdb387be6"
                        ),
                    },
                    "test_outputs.py": {
                        "size": 3752,
                        "sha256": (
                            "09756f87d1a29df533e86c5c7d5fd14f"
                            "64acb17b03cabb55921bb2890d368e5d"
                        ),
                    },
                }
            }
        },
    },
    "schemelike-metacircular-eval": {
        "bindings": {
            "environment/Dockerfile": {
                "sha256": (
                    "9b3df76222e16aad360fbd34cb0f71a0"
                    "be8986052c065b10b92c0cdf417b25c7"
                )
            }
        },
        "fixtures": {
            "environment/tests": {
                "files": {
                    "interp.py": {
                        "size": 17578,
                        "sha256": (
                            "efb8b5cdcf78b73afcf39d59600a1f35"
                            "5ca89b7bac9854bb01f110cc77bea2c1"
                        ),
                    },
                    "shadow_test/01-factorial.scm": {
                        "size": 548,
                        "sha256": (
                            "540e81fac476f04dc510ba107721d606"
                            "ac980760088b2136889e7d4bf884e5c5"
                        ),
                    },
                    "shadow_test/02-fibonacci.scm": {
                        "size": 811,
                        "sha256": (
                            "628957171e0c4a3ee373635923fcd29e"
                            "75bdf4bf13a402ac26fe94a5fc1443ac"
                        ),
                    },
                    "shadow_test/03-list-operations.scm": {
                        "size": 1198,
                        "sha256": (
                            "fe8f17f59fe4045582fce363d52df95b"
                            "a7c4de7345542c8bd4993a9f2f396235"
                        ),
                    },
                    "shadow_test/04-higher-order.scm": {
                        "size": 988,
                        "sha256": (
                            "9c2eba8c91bb7b224de56d789207d2ea"
                            "ad98bbe1f8c360d6eca4f014f42f9230"
                        ),
                    },
                    "shadow_test/05-simple-io.scm": {
                        "size": 947,
                        "sha256": (
                            "1eba30db30824fcf6048ea8e49b84e85"
                            "c866cefce30862fce49b300e4416843c"
                        ),
                    },
                    "shadow_test/06-interactive-io.scm": {
                        "size": 1032,
                        "sha256": (
                            "4fbc0e2d6e42c5a9495e549ccb13c02f"
                            "caeddf8fdaf8d2cf5de833116f12610a"
                        ),
                    },
                    "shadow_test/08-progn-sequencing.scm": {
                        "size": 1087,
                        "sha256": (
                            "3bf8236dc5356d29ab8dbfe1b0f4c519"
                            "354fbb23c8f3eaf946779c28b80feea3"
                        ),
                    },
                    "shadow_test/09-mutual-recursion.scm": {
                        "size": 986,
                        "sha256": (
                            "3bfa1f77e602c7039f8c8c70315e6d4f"
                            "ff6eed737dab0f0398e5bdf690137c2c"
                        ),
                    },
                    "shadow_test/10-advanced-features.scm": {
                        "size": 2052,
                        "sha256": (
                            "b69ef497088fcf0aec388789a17561b7"
                            "83b8cdd5915719915a51c5ba189c31ff"
                        ),
                    },
                    "shadow_test/accumulator_patterns.scm": {
                        "size": 1427,
                        "sha256": (
                            "8b9192796a6f9c3155cc5e44d0a0ba6a"
                            "46d20a0d94e265b69b23ec8af43e4a07"
                        ),
                    },
                    "shadow_test/binary_tree.scm": {
                        "size": 1342,
                        "sha256": (
                            "5a3dafc8844969cebb5809f253f4e54d"
                            "e7df480f378da8197f870badef03ee47"
                        ),
                    },
                    "shadow_test/church_numerals.scm": {
                        "size": 1225,
                        "sha256": (
                            "31d075785f2f605bac3bd9ac2d99fcf7"
                            "eaaed6686eb9afeab1d40bf5f35bbf2c"
                        ),
                    },
                    "shadow_test/closures.scm": {
                        "size": 911,
                        "sha256": (
                            "c7d025a376987f5ee22f529847b66eaf"
                            "53f0af7033acbb4055cedb734168d612"
                        ),
                    },
                    "shadow_test/continuation_passing.scm": {
                        "size": 1133,
                        "sha256": (
                            "79e7445c42227846f1adfaf08c17e278"
                            "aac7a34df77482900b068be4fd248080"
                        ),
                    },
                    "shadow_test/currying.scm": {
                        "size": 1610,
                        "sha256": (
                            "690a8cccbb1d249c8f6fcabc0193cecc"
                            "5d0e4c1af39a0bb67c7e95fcff8e393e"
                        ),
                    },
                    "shadow_test/filter_operations.scm": {
                        "size": 749,
                        "sha256": (
                            "485a0563b81d002e368c5e4b2b7cc98a"
                            "5306163701053630f416e3b783a2a238"
                        ),
                    },
                    "shadow_test/fold_operations.scm": {
                        "size": 821,
                        "sha256": (
                            "461b33db6b3f5580122d4c6dff0fd6d1"
                            "1c7f044865ffd684ade67d9b296a5a24"
                        ),
                    },
                    "shadow_test/function_composition.scm": {
                        "size": 1194,
                        "sha256": (
                            "65ceee00188b12c3549134449e2f938d"
                            "010c2c97dba090f5b53244abb3579b1f"
                        ),
                    },
                    "shadow_test/lazy_evaluation.scm": {
                        "size": 1294,
                        "sha256": (
                            "edd95748de14aadf916c65209b5bcb87"
                            "59d3e33b7ec935289a5128a656d33bec"
                        ),
                    },
                    "shadow_test/list_operations.scm": {
                        "size": 1680,
                        "sha256": (
                            "660963851ecb49639f66557bd88db1e7"
                            "3db323186742145f33cb2e14d3af1103"
                        ),
                    },
                    "shadow_test/map_operations.scm": {
                        "size": 651,
                        "sha256": (
                            "974ac42d892f4b62b9b21ef784458162"
                            "4dad811b38d35944f1005cc47f249856"
                        ),
                    },
                    "shadow_test/memoization.scm": {
                        "size": 1644,
                        "sha256": (
                            "25482c1912fab1235651b1b7acd727f2"
                            "ea6a55dc5c1919f841b44cfc32107b05"
                        ),
                    },
                    "shadow_test/mutual_recursion.scm": {
                        "size": 1913,
                        "sha256": (
                            "2fbc9562e863cb2b325f86419fb2a758"
                            "8265aaf5576295550722ee4274663712"
                        ),
                    },
                    "shadow_test/nested_defines.scm": {
                        "size": 1154,
                        "sha256": (
                            "23ad3b2f936949501466da784511ea2e"
                            "6215e2b198ca371bef86f6af877ca923"
                        ),
                    },
                    "shadow_test/oeis_sequences.scm": {
                        "size": 1943,
                        "sha256": (
                            "1b586df6af2429a54808f7587f60021b"
                            "a2b2c9bcc2ef2f9cbe44339699853c62"
                        ),
                    },
                    "shadow_test/oeis_sequences2.scm": {
                        "size": 2364,
                        "sha256": (
                            "300da0b0dc20b883e01142adea9eb6da"
                            "1a583a1b969ac0be47aa32c1ab66340e"
                        ),
                    },
                    "shadow_test/oeis_sequences3.scm": {
                        "size": 2565,
                        "sha256": (
                            "dea198e874bf518b93c8406a843b64c1"
                            "586cf4ce780fec8c444f8343e9322c75"
                        ),
                    },
                    "shadow_test/recursive_structures.scm": {
                        "size": 2994,
                        "sha256": (
                            "64f1a430bf04a627f5e27bf004805544"
                            "b60406f8a123d186516774dfcf3846cd"
                        ),
                    },
                    "shadow_test/test_read.scm": {
                        "size": 90,
                        "sha256": (
                            "fda448c22685e2f9af37ff7b986ee5e9"
                            "06d485a2db16f62eec113149f866870f"
                        ),
                    },
                    "shadow_test/variadic_functions.scm": {
                        "size": 2434,
                        "sha256": (
                            "ac940ac0273e87ee06280fee192194ab"
                            "5cdc14c88b61da9cfba92105e66b8f2f"
                        ),
                    },
                    "shadow_test/y_combinator.scm": {
                        "size": 877,
                        "sha256": (
                            "38d25b02d54342ab5610ad03fcef68c5"
                            "f1d4eef8902295645f6acceb853c9860"
                        ),
                    },
                    "test/01-factorial.scm": {
                        "size": 497,
                        "sha256": (
                            "2623000a742c63d50ae1851854826247"
                            "caee129c7d1613be6c7131d21f26a6ad"
                        ),
                    },
                    "test/02-fibonacci.scm": {
                        "size": 686,
                        "sha256": (
                            "db769cef446d5da9e9b1abccdf9ca644"
                            "e239938095a98c21551aee25255a57d4"
                        ),
                    },
                    "test/03-list-operations.scm": {
                        "size": 1033,
                        "sha256": (
                            "1a14b4100dedef30010fed62ea9fd295"
                            "add1b0facb2e8e6e27c8d8eb3d90111b"
                        ),
                    },
                    "test/04-higher-order.scm": {
                        "size": 894,
                        "sha256": (
                            "59cd17bbffad641a37729b17c5bf9178"
                            "b8bae7289fe89cc7135eb0bfec2b4fd6"
                        ),
                    },
                    "test/05-simple-io.scm": {
                        "size": 921,
                        "sha256": (
                            "3deeb3275df1b771449ebaebfcb9a934"
                            "f375415e138c5e9f3685516c69a1f7a0"
                        ),
                    },
                    "test/06-interactive-io.scm": {
                        "size": 992,
                        "sha256": (
                            "aa3cae79b79dca90ac9d61a1babf64d6"
                            "a5bb6559798c7727c11be02d8ddfd216"
                        ),
                    },
                    "test/08-progn-sequencing.scm": {
                        "size": 1067,
                        "sha256": (
                            "4c0a4d980cf4223d1d17715d58adbe27"
                            "dc120eced257a0d9f42de952c094bc5b"
                        ),
                    },
                    "test/09-mutual-recursion.scm": {
                        "size": 895,
                        "sha256": (
                            "939e18f4bd25b5ab0e2a4a767bf7eb6b"
                            "0d8fb3530d28bf236f06cf27f2d90ee8"
                        ),
                    },
                    "test/10-advanced-features.scm": {
                        "size": 1945,
                        "sha256": (
                            "c4cc5fb412df363875768c6a1e645255"
                            "f6bc8f9ddf988d1ec2f4a266cedb8ec7"
                        ),
                    },
                    "test/README.md": {
                        "size": 2108,
                        "sha256": (
                            "1f2174c7f12721f9f1898cda190c2886"
                            "fb3ef9d35fd085f315da5814657104ae"
                        ),
                    },
                    "test/accumulator_patterns.scm": {
                        "size": 1410,
                        "sha256": (
                            "50d246e00577d1f3ab3f0462c2b9618e"
                            "a63680c33fcca12369cd1707b010cb5f"
                        ),
                    },
                    "test/binary_tree.scm": {
                        "size": 1311,
                        "sha256": (
                            "c95f59ccac1ea4a9c846afddc993aa40"
                            "ac081c0f9e6731544530109b269b67ae"
                        ),
                    },
                    "test/calculator.scm": {
                        "size": 341,
                        "sha256": (
                            "a09213ec8a2ec52486b9346c420ddb7c"
                            "537576ef71b1cc5c6ec61d13d9139f61"
                        ),
                    },
                    "test/church_numerals.scm": {
                        "size": 1179,
                        "sha256": (
                            "f37d858f32a9c5ba8868d094018c9251"
                            "6acadf0ea4e55b7c36f14320cb0c69a6"
                        ),
                    },
                    "test/closures.scm": {
                        "size": 904,
                        "sha256": (
                            "3ecfc35289479288876e20bf7f55e5b8"
                            "eda84acd35937e89e3d062308a99aeff"
                        ),
                    },
                    "test/continuation_passing.scm": {
                        "size": 1104,
                        "sha256": (
                            "01049581e582f7d35ef40ef68e1827d0"
                            "12da619beea57c1c74675a5f245318d7"
                        ),
                    },
                    "test/currying.scm": {
                        "size": 1578,
                        "sha256": (
                            "2844d54eee9a94af05a11b4aae06d6e7"
                            "823d193f17235c8f90bf98926cbca75d"
                        ),
                    },
                    "test/filter_operations.scm": {
                        "size": 719,
                        "sha256": (
                            "f6bc75f6da9ece96c0616e3570e4df59"
                            "d0f2eb4655375d3a46b0349c86cc5dd8"
                        ),
                    },
                    "test/fold_operations.scm": {
                        "size": 800,
                        "sha256": (
                            "05aab492ad914baecd19cf454ed587e7"
                            "a031e94b8990500eb1c869c15da6fc0b"
                        ),
                    },
                    "test/function_composition.scm": {
                        "size": 1397,
                        "sha256": (
                            "9b56dc78823e7d35adb213744c0f8e95"
                            "684074d6a12bb98c8c05755788be5b06"
                        ),
                    },
                    "test/lazy_evaluation.scm": {
                        "size": 1279,
                        "sha256": (
                            "ea5912a53a35b65bf2bee9483dca9081"
                            "4b8baf52ae3ae50c2d4589f794dca54d"
                        ),
                    },
                    "test/list_operations.scm": {
                        "size": 1683,
                        "sha256": (
                            "d7e70621afbbb787cf646e2089bccfbd"
                            "3681fbb2e70325f3e50f56ccd30dbd9d"
                        ),
                    },
                    "test/map_operations.scm": {
                        "size": 637,
                        "sha256": (
                            "0cebddb3d4a50e4b6f6bfc0e8c12762d"
                            "3f42609030aef077d8ab4bedda4718d9"
                        ),
                    },
                    "test/memoization.scm": {
                        "size": 1694,
                        "sha256": (
                            "cf8202df22407dbba72ca7f660d8ab7c"
                            "d4ca962b215c36cc491d5c1a474c160b"
                        ),
                    },
                    "test/mutual_recursion.scm": {
                        "size": 1892,
                        "sha256": (
                            "a3dc23a96ec1cf05b0be4a4f0b6d3da9"
                            "e2bad1aa3f7a83c7566f71f980a67fe2"
                        ),
                    },
                    "test/nested_defines.scm": {
                        "size": 1133,
                        "sha256": (
                            "21faa0ccaf744cb8c9d283bbfd0c36e1"
                            "95c803c85f511e70a99267c0a85b6216"
                        ),
                    },
                    "test/oeis_sequences.scm": {
                        "size": 2009,
                        "sha256": (
                            "d1f77161b367176b3dfab55a34466e51"
                            "1c602c7ae359e05f5a715627b93dca6a"
                        ),
                    },
                    "test/oeis_sequences2.scm": {
                        "size": 2351,
                        "sha256": (
                            "5679ef0f99743114d8c06edcdcde1fea"
                            "9474b71aeb57c2069f1ee33df1970bce"
                        ),
                    },
                    "test/oeis_sequences3.scm": {
                        "size": 2555,
                        "sha256": (
                            "5dc8b44158b2648a6e9766f6bcdf2155"
                            "3a07bf487d79e64ebb418511ef3b8186"
                        ),
                    },
                    "test/recursive_structures.scm": {
                        "size": 2780,
                        "sha256": (
                            "67838ff5bac26ea359139720adec1d57"
                            "00176147b0062065c7def9715e8a2aeb"
                        ),
                    },
                    "test/test_read.scm": {
                        "size": 84,
                        "sha256": (
                            "5b9ee381c3cf45b2fc8c2e7b490857fb"
                            "67f1ac78653b586d7f2848daf6853809"
                        ),
                    },
                    "test/variadic_functions.scm": {
                        "size": 2468,
                        "sha256": (
                            "c9b847c50840c6977904e5033a07f610"
                            "8cc3a54012b02d916e79025fb43e0f6e"
                        ),
                    },
                    "test/y_combinator.scm": {
                        "size": 846,
                        "sha256": (
                            "971144dcb2b04aaa3b34d9279459bd7d"
                            "2e8256c585d17809465848c2589d36d8"
                        ),
                    },
                    "test_outputs.py": {
                        "size": 6823,
                        "sha256": (
                            "fbb84e3c0c2f72ed7de90f54380f8600"
                            "52c16155e7d0c9076cd57c966e9be7ed"
                        ),
                    },
                }
            }
        },
    },
}
