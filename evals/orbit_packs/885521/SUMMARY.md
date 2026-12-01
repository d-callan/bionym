# BioNym evidence pack: 885521

- query: `885521`
- outcome: **resolved**
- nodes: 67  edges: 67

## Verified claims

1. egtD is a protein-coding gene located in the genome of Mycobacterium tuberculosis H37Rv.
   > egtD -in_organism-> Mycobacterium tuberculosis H37Rv (1.00) …   885521 -is_a-> ncbi_gene (1.00) …   885521 -same_as-> egtD (1.00) …   885521 -same_as-> EGTD_MYCTU (1.00)   885521 -same_as-> mtu:Rv3701c (1.00)   885521 -same_as-> mtv:RVBD_3701c (1.00)
2. egtD is situated on chromosome NC_000962.3 and is part of genome assembly GCF_000195955.2.
   > egtD -annotated_in-> GCF_000195955.2 (1.00) …   egtD -in_assembly-> GCF_000195955.2 (1.00) …   egtD -located_on-> NC_000962.3 (1.00)
3. egtD encodes a SAM-dependent methyltransferase, as indicated by the presence of Pfam Methyltransf_33 and Interpro SAM-dependent MTase domains.
   > EGTD_MYCTU -has_domain-> Interpro: MTase_SAM-like (1.00)   EGTD_MYCTU -has_domain-> Interpro: SAM-dependent_MTases_sf (1.00)   EGTD_MYCTU -has_domain-> Pfam: Methyltransf_33 (1.00)
4. egtD possesses L-histidine N(alpha)-methyltransferase activity and general protein methyltransferase activity.
   > EGTD_MYCTU -has_go_term-> L-histidine N(alpha)-methyltransferase activity (1.00)   EGTD_MYCTU -has_go_term-> protein methyltransferase activity (1.00)
5. egtD functions in the ergothioneine biosynthetic process.
   > EGTD_MYCTU -has_go_term-> ergothioneine biosynthetic process (1.00)
6. egtD participates in histidine metabolism and broader metabolic pathways, including biosynthesis of secondary metabolites.
   > mtu:Rv3701c -in_pathway-> Histidine metabolism (1.00)   mtu:Rv3701c -in_pathway-> Metabolic pathways (1.00)   mtu:Rv3701c -in_pathway-> Biosynthesis of secondary metabolites (1.00)   mtv:RVBD_3701c -in_pathway-> Histidine metabolism (1.00)   mtv:RVBD_3701c -in_pathway-> Metabolic pathways (1.00)   mtv:RVBD_3701c -in_pathway-> Biosynthesis of secondary metabolites (1.00)
7. egtD contains EgtD-specific domains, including EgtD, EgtD_Actinobacteria, EgtD_Methyltrsf, and EasF, consistent with a specialized role in actinobacterial ergothioneine biosynthesis.
   > EGTD_MYCTU -has_domain-> Interpro: EasF (1.00)   EGTD_MYCTU -has_domain-> Interpro: EgtD (1.00)   EGTD_MYCTU -has_domain-> Interpro: EgtD_Actinobacteria (1.00)   EGTD_MYCTU -has_domain-> Interpro: EgtD_Methyltrsf (1.00)
8. egtD has orthologs across multiple bacterial species, including Mycobacterium, Cyanobacteria, and other actinobacteria.
   > Q31NP3 -ortholog_of-> A0A0H3K076 (1.00)   Q31NP3 -ortholog_of-> CAK28779.1 {EMBL:CT978603} (1.00)   Q31NP3 -ortholog_of-> K9PC61 (1.00)   Q31NP3 -ortholog_of-> WP_011359307.1 (1.00)   Q31NP3 -ortholog_of-> Q7U8W3 (1.00)   Q31NP3 -ortholog_of-> WP_006043307.1 (1.00)   Q31NP3 -ortholog_of-> ABB35925.1 (1.00)   Q31NP3 -ortholog_of-> K9UGP3 (1.00)   Q31NP3 -ortholog_of-> CAK24441.1 {EMBL:CT971583} (1.00)   Q31NP3 -ortholog_of-> WP_011620220.1 (1.00)   Q31NP3 -ortholog_of-> WP_012595466.1 (1.00)   Q31NP3 -ortholog_of-> B7K051 (1.00)   Q31NP3 -ortholog_of-> A7HT95 (1.00)   Q31NP3 -ortholog_of-> D9QK31 (1.00)
9. egtD was originally identified in the complete genome sequence of Mycobacterium tuberculosis and has been subsequently re-annotated and reviewed in TubercuList.
   > egtD -cited_in-> TubercuList--10 years after. (1.00)   egtD -cited_in-> Re-annotation of the genome sequence of Mycobacterium tuberculosis H37Rv. (1.00)   egtD -cited_in-> Deciphering the biology of Mycobacterium tuberculosis from the complete genome sequence. (1.00)
10. egtD is synonymous with the locus tags Rv3701c and RVBD_3701c, the UniProt accession Q31NP3, and the NCBI gene identifier 885521.
   > 885521 -same_as-> egtD (1.00)   885521 -same_as-> Q31NP3 (1.00) …   885521 -same_as-> EGTD_MYCTU (1.00)   885521 -same_as-> mtu:Rv3701c (1.00)   885521 -same_as-> mtv:RVBD_3701c (1.00)

Full evidence graph: `graph.json` in this directory (nodes with attrs, edges with evidence/confidence).
